// Copyright 2026 Ching-Yao Tang
//
// Sequential CPU solver, selected with -arch cpu3.
//
// The depth-first search and the branch-and-bound loop are written directly against VStore and
// PIR: this file owns the decision stack, the node counting and the backtracking, and drives the
// abstract domains only through propagation, domain access and snapshot/restore of the store.
// Propagation is change-driven: a worklist re-runs only the constraints whose variables changed,
// and the search seeds it from the branching decisions themselves instead of recording which
// domains a backtrack touched.
// It is also the architecture a CPU-only build can run: the other entry point compiles to a stub
// that refuses to solve without a CUDA compiler.
//
// Solver state is split by write ownership:
// SharedProblem is built once and then read only,
// Worker holds everything one search thread mutates,
// so a multi-threaded variant can reuse the search loop with only the entry point rewritten.

#ifndef TURBO_CPU_SOLVING_HPP
#define TURBO_CPU_SOLVING_HPP

#include "common_solving.hpp"
#include "light_branch.hpp"
#include "search_strategy.hpp"

namespace cpu3 {

template <class Itv> using IStore     = typename CP<Itv>::IStore;
template <class Itv> using IProp      = typename CP<Itv>::IProp;
template <class Itv> using LIStore    = typename CP<Itv>::LIStore;
template <class Itv> using BasicAlloc = typename CP<Itv>::basic_allocator_type;
template <class Itv> using StoreAlloc = typename IStore<Itv>::allocator_type;   // store.snapshot() returns snapshot_type<StoreAlloc>
template <class Itv> using value_t    = typename Itv::value_type;
template <class Itv> using LB2        = typename Itv::lb_type::basic_type;   // lower-bound lattice LB: meet = max
template <class Itv> using UB2        = typename Itv::ub_type::basic_type;   // upper-bound lattice UB: meet = min
template <class Itv> using StrategiesType = SearchStrategies<BasicAlloc<Itv>>;

/** Built once, then frozen. A multi-threaded variant keeps one instance shared by all search threads. */
template <class Itv>
struct SharedProblem {
  // Not const: PIR::deduce mutates the store through `sub`.
  // A multi-threaded variant moves this member into Worker: each search thread needs its own
  // PIR shell pointing at its own store, while the bytecodes stay shared through
  // battery::root_ptr (see the sharing path of PIR::init_bytecodes).
  IProp<Itv>& iprop;
  int num_vars;
  int num_constraints;

  // Reverse index (CSR): variable vid -> the constraints that depend on it.
  battery::vector<int> csr;            // at most 3 * C ints (operand de-duplication below)
  battery::vector<int> csr_offset;     // V + 1 ints; csr_offset[v]..csr_offset[v+1] are v's constraints

  const StrategiesType<Itv>& strategies;
  int   first_strategy;                // skip the EPS strategy: eps_var_order != "default" ? 1 : 0
  // = cp.minimize_obj_var.vid(); -1 means a satisfaction problem. The sentinel is the same
  // convention AVar already uses: AVar::vid() returns -1 for an untyped variable, which is how
  // a missing objective is encoded upstream. Holding a vid rather than an AVar also matches
  // VStore::project, which takes an `int`.
  int   obj_vid;

  SharedProblem(IProp<Itv>& iprop, int num_vars, const StrategiesType<Itv>& strategies,
                int first_strategy, int obj_vid)
   : iprop(iprop)
   , num_vars(num_vars)
   , num_constraints(iprop.num_deductions())
   , csr()
   , csr_offset(num_vars + 1, 0)
   , strategies(strategies)
   , first_strategy(first_strategy)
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

/** Per-worker propagation queue. The CSR lives in SharedProblem; this only binds const
 *  references to it. The public interface matches lala-core's WorklistFixpointCPU,
 *  minus the CSR ownership. */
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

/** Search state owned by a single thread. A multi-threaded variant gives each thread its
 *  own instance; nothing here is shared. */
template <class Itv>
struct Worker {
  // Domain state
  IStore<Itv>& store;
  // The type must be snapshot_type<StoreAlloc>: VStore::snapshot(alloc) returns
  // snapshot_type<decltype(alloc)>, and we pass store.get_allocator() (= StoreAlloc),
  // not BasicAlloc.
  //
  // PLACEHOLDER VALUE at construction: the constructor below takes this snapshot
  // immediately, before the root node has been propagated, so it captures the unpropagated
  // domains rather than the real root. The real snapshot is taken in solve's main
  // search loop, at most once, at the iteration where W.depth == 0, right after that
  // iteration's fixpoint and before the first branch is pushed. It has to be taken there and
  // not earlier: every later backtrack restores this snapshot without re-running any
  // propagator, which is sound only if the snapshot is itself already a propagation
  // fixpoint -- an unpropagated snapshot would let backtracking silently restore a domain
  // some propagator never got the chance to narrow.
  // Skipped entirely when the root store is already bot after that first fixpoint: the main
  // loop breaks immediately on that same iteration (depth == 0, is_leaf), so no backtrack
  // ever runs and this placeholder is never read.
  typename IStore<Itv>::template snapshot_type<StoreAlloc<Itv>> root_snapshot;
  // The cursor values to restore on backtracking. Without subproblem splitting the root is
  // the whole tree, so these end up equal to their initial values -- the depth-0 capture in
  // solve assigns them every run, making that assignment dead today. The lines are kept
  // rather than special-cased because a future subproblem variant starts its root cursor
  // wherever the subproblem split left off, not at the strategy's initial position.
  int root_strategy;
  int root_next_var;

  // Search state
  battery::vector<LightBranch<Itv>> decisions;
  int depth;
  int current_strategy;
  int next_unassigned_var;

  // Propagation state
  WorklistQueue wl;

  // Branch-and-bound state
  bool    has_best;
  value_t<Itv> best_bound;
  LIStore<Itv>& best_store;

  // Statistics
  Statistics<BasicAlloc<Itv>>& stats;

  Worker(const SharedProblem<Itv>& P, IStore<Itv>& store, LIStore<Itv>& best_store, Statistics<BasicAlloc<Itv>>& stats)
   : store(store)
   , root_snapshot(store.snapshot(store.get_allocator()))
   , root_strategy(P.first_strategy), root_next_var(0)
   , decisions(64)
   , depth(0)
   , current_strategy(P.first_strategy), next_unassigned_var(0)
   , wl(P)
   , has_best(false), best_bound(0)
   , best_store(best_store)
   , stats(stats)
  {}
};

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
 *    - unbounded is TEMPORARY: propagation may give the variable finite bounds later.
 *      Advancing past it would permanently abandon that variable on this path.
 *  Violating this loses solutions silently. The correct behaviour is
 *  SplitStrategy::move_to_next_unassigned_var.
 *
 *  Deliberately NOT named ..._branching: the cursor tracks the boundary of the assigned
 *  prefix, not the variable we will branch on. They differ for two independent reasons:
 *  (a) the variable it stops at may be unbounded and therefore unsplittable;
 *  (b) FIRST_FAIL and friends pick some other variable in [cursor, n).
 */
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
 *  The key does two things at once:
 *    (1) extracts the value being compared (width / upper bound / lower bound)
 *    (2) encodes the comparison direction through its return type (UB2 or LB2) -- UB's
 *        meet is min, LB's meet is max.
 *  So all four variable orders share this one loop; only the lambda passed in differs.
 *
 *  The single line `best.meet(challenger)` both "updates the best value" and "answers
 *  whether to switch index": it only returns true on a STRICT improvement, so on a tie best_i
 *  is left unchanged -- tie-breaking is "smallest index", matching SplitStrategy. */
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
    // INPUT_ORDER / RANDOM want the "first" splittable variable, so they leave as soon as
    // one is found. RANDOM follows the same path because randomisation already happened
    // once, during preprocess, when shuffle_random_strategies shuffled vars.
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
 *      in solve (step IV below) additionally resets it wholesale to the root position,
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

/** Push a branching decision onto the decisions stack.
 *  The four value-order formulas are transcribed to match barebones::push_decision, which is
 *  already proven equivalent to SplitStrategy::make_branch.
 *  Pure arithmetic, zero heap allocation -- contrast SplitStrategy, which builds a TFormula
 *  and runs the formula interpreter twice per node. */
template <class Itv>
inline void push_decision(Worker<Itv>& W, int x, ValueOrder vo) {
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
      // MEDIAN does not apply to the interval domain. Unreachable today -- it only arrives
      // through an EPS-generated strategy, and cpu3 always skips the EPS strategy (see
      // SharedProblem::first_strategy) -- but assert(false) alone compiles to nothing under
      // NDEBUG, which is how release builds run. Without a guard that still fires there,
      // execution would fall through leaving b.children[] holding whatever this decisions[]
      // slot held from an earlier, unrelated node, and that stale domain would get embedded
      // as if it were this split's outcome: a silently wrong answer rather than a crash.
      // Fail loudly in every build instead.
      assert(false);
      printf("%% ERROR: push_decision received ValueOrder::MEDIAN, which the interval domain "
             "does not support.\n");
      exit(EXIT_FAILURE);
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
 *  identical: CP::print_solution(const BestStore&) calls
 *  solver_output.print_solution(env, best_store, *simplifier), which never references `stats`
 *  or `solutions`, and stats.print_mzn_separator(), whose whole body
 *  is printf("----------\n"). Neither can observe the counter, and its only other reader, the
 *  early-stop check, comes after both steps in either order.
 *
 *  Using lb(obj) is correct for both ways a leaf can turn out to be entirely a solution:
 *    - at ALL_ASSIGNED, obj is a singleton, so lb == ub
 *    - at a NO_SPLITTABLE rescue, every propagator is entailed, so the whole box is a
 *      solution and lb(obj) is the best value within it (the rescue branch in
 *      solve's main loop takes this path) */
template <class Itv>
inline bool record_solution(const SharedProblem<Itv>& P, Worker<Itv>& W, CP<Itv>& cp) {
  if(P.obj_vid >= 0) {
    value_t<Itv> v = W.store.project(P.obj_vid).lb().load();
    if(W.has_best && v >= W.best_bound) { return false; }
    W.best_bound = v;
    W.has_best = true;
  }
  W.store.extract(W.best_store);      // copies the whole data array and marks it non-bot
  ++cp.stats.solutions;
  if(cp.is_printing_intermediate_sol()) { cp.print_solution(W.best_store); }
  // Satisfaction only: an optimization run keeps going until the tree is exhausted.
  if(P.obj_vid < 0 && cp.config.stop_after_n_solutions != 0
     && cp.stats.solutions >= cp.config.stop_after_n_solutions) {
    cp.prune();
    return true;
  }
  return false;
}

/** Whether every propagator is currently entailed. O(C), and only on the rescue path. */
template <class Itv>
inline bool all_entailed(const SharedProblem<Itv>& P, const Worker<Itv>& W) {
  for(int i = 0; i < P.num_constraints; ++i) {
    if(!P.iprop.ask(i)) { return false; }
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

/** Solve the preprocessed problem `cp`, where the domains of the variables are intervals of type `Itv`. */
template <class Itv>
void solve(CP<Itv>& cp, const std::chrono::steady_clock::time_point& start) {
  cp.stats.print_stat("abstract_domain", name_of_abstract_domain<Itv>());

  SharedProblem<Itv> P(
    *cp.iprop,
    cp.store->vars(),
    cp.strategies,
    // Skip the EPS strategy. When -eps_var_order is given, push_eps_strategy inserts it at
    // index 0 with an empty variable list, and an empty list
    // means "every variable" -- so it would impose its own order on the whole tree in place
    // of the search annotations the model declared. It exists to carve out subproblems for
    // parallel search, which a sequential solver has no use for.
    cp.config.eps_var_order != "default" ? 1 : 0,
    cp.objective.is_satisfaction() ? -1 : cp.minimize_obj_var.vid());
  Worker<Itv> W(P, *cp.store, *cp.best, cp.stats);

  auto run = [&](int c) {
    auto bc  = P.iprop.load_deduce(c);
    int mask = P.iprop.deduce(bc);
    if(mask & 0b100) { W.wl.activate(bc.x); }
    if(mask & 0b010) { W.wl.activate(bc.y); }
    if(mask & 0b001) { W.wl.activate(bc.z); }
  };

  // Repeatedly propagate to a fixpoint, pick a branching variable, and descend into a
  // child; when a leaf is reached (a full assignment, a failed store, or nothing left to
  // branch on), backtrack to the next unexplored sibling by restoring the root snapshot and
  // replaying the decisions still on the path, until the whole tree has been explored.
  W.wl.activate_all();
  W.depth = 0;
  W.current_strategy    = P.first_strategy;
  W.next_unassigned_var = 0;
  W.has_best = false;

  block_signal_ctrlc();
  while(true) {
    if(must_quit(cp) || !check_timeout(cp, start)) {
      break;
    }

    // -- I. Apply the current best bound --
    // The embed call doubles as the if-condition: it is itself the act of applying the
    // bound, and its return value decides whether to activate.
    // On a left branch the bound was already inherited from the parent -> embed returns
    // false -> no activate (skips propagation that would find nothing new).
    // After a backtrack, restore widens obj back to its root value -> embed returns true ->
    // activate -> the bound's consequences get re-propagated.
    // This replaces SearchTree::deduce_root's approach of folding the bound into the root
    // and re-taking an unpropagated snapshot of it -- and is why root_snapshot here is
    // always a fixpoint.
    if(P.obj_vid >= 0 && W.has_best) {
      if(W.store.embed(P.obj_vid,
           Itv(Itv::lb_type::top(), typename Itv::ub_type(W.best_bound - value_t<Itv>{1})))) {
        W.wl.activate(P.obj_vid);   // bound-driven activate: re-propagate the strengthened objective
      }
    }

    // -- II. Propagate to a fixpoint --
    auto t = W.stats.start_timer_host();
    W.stats.fixpoint_iterations += W.wl.fixpoint(run, [&]{ return W.store.is_bot(); });
    t = W.stats.stop_timer(Timer::FIXPOINT, t);

    // -- III. Analyze the node, then branch --
    // The four statements below are a local version of the CP::on_node() Turbo 1.3 removed.
    W.stats.nodes++;
    W.stats.depth_max = battery::max(W.stats.depth_max, W.depth);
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
      auto r = select_branching_var(P, W, x, vo);
      if(r == SelectResult::SPLIT) {
        push_decision(W, x, vo);
        auto& b = W.decisions[W.depth - 1];
        if(cp.config.verbose_solving >= 3) {
          const Itv& d0 = W.store.project(b.var);
          printf("%% D%d split v%d [%lld..%lld] -> L[%lld..%lld] R[%lld..%lld]\n",
            W.depth - 1, b.var,
            (long long)d0.lb().load(), (long long)d0.ub().load(),
            (long long)b.children[0].lb().load(), (long long)b.children[0].ub().load(),
            (long long)b.children[1].lb().load(), (long long)b.children[1].ub().load());
        }
        // decision-driven activate; run() above is the propagation-driven one
        if(W.store.embed(b.var, b.next())) {
          W.wl.activate(b.var);
        }
        is_leaf = false;
      }
      else if(r == SelectResult::ALL_ASSIGNED) {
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
        is_leaf = true;
        stop_now |= record_solution(P, W, cp);
      }
      else {
        // NO_SPLITTABLE: an unbounded variable blocks every remaining strategy.
        is_leaf = true;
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
            printf("%% WARNING: objective has no finite lower bound, "
                   "search is not exhaustive\n");
          }
        }
        else if(all_entailed(P, W)) {
          // Every propagator holds over the whole remaining box, so any point in it is a
          // solution. Pin the free variables to one such point so that what gets printed is
          // a concrete assignment rather than an unbounded interval: the printer emits
          // lb() per variable, which would otherwise
          // render an unbounded lower bound as the top symbol.
          materialize_free_vars(P, W);
          stop_now |= record_solution(P, W, cp);
        }
        else if(cp.config.verbose_solving >= 1) {
          printf("%% WARNING: infinite element detected during branching, "
                 "search is not exhaustive\n");
        }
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
  cp.print_final_solution();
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
  cp.config.or_nodes = 1;              // single-threaded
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
