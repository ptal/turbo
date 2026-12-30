// Copyright 2022 Pierre Talbot

#ifndef TURBO_CONFIG_HPP
#define TURBO_CONFIG_HPP

#include "battery/allocator.hpp"
#include "battery/string.hpp"
#include "battery/utility.hpp"
#include <cassert>
#include <cinttypes>
#include <limits>
#include <optional>

#ifdef __CUDACC__
  #include <cuda.h>
#endif

enum class Arch {
  BAREBONES
};

enum class FixpointKind {
  AC1,
  WAC1
};

enum class InputFormat {
  XCSP3,
  FLATZINC,
  TCN
};

/** The abstract universe of the variables during the solving (see `select_universe`).
 * With a bounded arithmetic (`B*`), there is no infinity and no overflow check.
 * With an infinity arithmetic (`INF*`), an overflow is saturated to an infinite bound.
 * The floating-point numbers represent integers, below 2^24 for `float` and 2^53 for `double`. */
enum class UniverseKind {
  B16, INF16,
  B32, INF32,
  /** Always used during preprocessing. */
  INF64,
  BFLOAT, INFFLOAT,
  BDOUBLE, INFDOUBLE,
  /** Select the lightest universe that is sound for the instance. */
  AUTO
};

CUDA inline const char* name_of_universe(UniverseKind universe) {
  switch(universe) {
    case UniverseKind::B16: return "b16";
    case UniverseKind::INF16: return "inf16";
    case UniverseKind::B32: return "b32";
    case UniverseKind::INF32: return "inf32";
    case UniverseKind::INF64: return "inf64";
    case UniverseKind::BFLOAT: return "bfloat";
    case UniverseKind::INFFLOAT: return "inffloat";
    case UniverseKind::BDOUBLE: return "bdouble";
    case UniverseKind::INFDOUBLE: return "infdouble";
    case UniverseKind::AUTO: return "auto";
    default: assert(0); return "Unknown";
  }
}

template<class Allocator>
struct Configuration {
  using allocator_type = Allocator;
  bool print_intermediate_solutions; // (only optimization problems).
  size_t stop_after_n_solutions; // 0 for all solutions (satisfaction problems only).
  size_t stop_after_n_nodes; // size_t MAX values for all nodes.
  size_t max_depth; // The maximum depth of the search tree of each subproblem (barebones only).
  bool free_search;
  bool print_statistics;
  int verbose_solving;
  bool print_ast;
  bool only_global_memory;
  bool disable_simplify;
  bool disable_network_analysis;
  size_t timeout_ms;
  size_t or_nodes;
  int subproblems_power;
  size_t subproblems_factor;
  size_t stack_kb;
  Arch arch;
  FixpointKind fixpoint;
  size_t wac1_threshold;
  UniverseKind universe;
  size_t seed;
  battery::string<allocator_type> dump_preprocessed_tcn;
  battery::string<allocator_type> eps_var_order;
  battery::string<allocator_type> eps_value_order;
  battery::string<allocator_type> problem_path;
  battery::string<allocator_type> version;
  battery::string<allocator_type> hardware;

  CUDA Configuration(const allocator_type& alloc = allocator_type{}):
    print_intermediate_solutions(false),
    stop_after_n_solutions(1),
    stop_after_n_nodes(std::numeric_limits<size_t>::max()),
    max_depth(10000),
    free_search(false),
    verbose_solving(0),
    print_ast(false),
    print_statistics(false),
    only_global_memory(false),
    disable_simplify(false),
    disable_network_analysis(false),
    timeout_ms(0),
    or_nodes(0),
    subproblems_power(-1),
    subproblems_factor(300),
    stack_kb(0),
    arch(Arch::BAREBONES),
    fixpoint(
      #ifdef __CUDACC__
        FixpointKind::WAC1
      #else
        FixpointKind::AC1
      #endif
    ),
    wac1_threshold(0),
    universe(UniverseKind::AUTO),
    seed(0),
    dump_preprocessed_tcn(alloc),
    eps_value_order("default", alloc),
    eps_var_order("default", alloc),
    problem_path(alloc),
    version(alloc),
    hardware(alloc)
  {}

  Configuration(Configuration<allocator_type>&&) = default;
  Configuration(const Configuration<allocator_type>&) = default;

  template<class Alloc>
  CUDA Configuration(const Configuration<Alloc>& other, const allocator_type& alloc = allocator_type{}) :
    print_intermediate_solutions(other.print_intermediate_solutions),
    stop_after_n_solutions(other.stop_after_n_solutions),
    stop_after_n_nodes(other.stop_after_n_nodes),
    max_depth(other.max_depth),
    free_search(other.free_search),
    print_statistics(other.print_statistics),
    verbose_solving(other.verbose_solving),
    print_ast(other.print_ast),
    only_global_memory(other.only_global_memory),
    disable_simplify(other.disable_simplify),
    disable_network_analysis(other.disable_network_analysis),
    timeout_ms(other.timeout_ms),
    or_nodes(other.or_nodes),
    subproblems_power(other.subproblems_power),
    subproblems_factor(other.subproblems_factor),
    stack_kb(other.stack_kb),
    arch(other.arch),
    fixpoint(other.fixpoint),
    wac1_threshold(other.wac1_threshold),
    universe(other.universe),
    seed(other.seed),
    dump_preprocessed_tcn(other.dump_preprocessed_tcn, alloc),
    eps_var_order(other.eps_var_order, alloc),
    eps_value_order(other.eps_value_order, alloc),
    problem_path(other.problem_path, alloc),
    version(other.version, alloc),
    hardware(other.hardware, alloc)
  {}

  template <class Alloc2>
  CUDA Configuration<allocator_type>& operator=(const Configuration<Alloc2>& other) {
    print_intermediate_solutions = other.print_intermediate_solutions;
    stop_after_n_solutions = other.stop_after_n_solutions;
    stop_after_n_nodes = other.stop_after_n_nodes;
    max_depth = other.max_depth;
    free_search = other.free_search;
    verbose_solving = other.verbose_solving;
    print_ast = other.print_ast;
    print_statistics = other.print_statistics;
    only_global_memory = other.only_global_memory;
    disable_simplify = other.disable_simplify;
    disable_network_analysis = other.disable_network_analysis;
    timeout_ms = other.timeout_ms;
    or_nodes = other.or_nodes;
    subproblems_power = other.subproblems_power;
    subproblems_factor = other.subproblems_factor;
    stack_kb = other.stack_kb;
    arch = other.arch;
    fixpoint = other.fixpoint;
    wac1_threshold = other.wac1_threshold;
    universe = other.universe;
    seed = other.seed;
    dump_preprocessed_tcn = other.dump_preprocessed_tcn;
    eps_var_order = other.eps_var_order;
    eps_value_order = other.eps_value_order;
    problem_path = other.problem_path;
    version = other.version;
    hardware = other.hardware;
    return *this;
  }

  CUDA void print_commandline(const char* program_name) {
    printf("%s -t %" PRIu64 " %s-n %" PRIu64 " %s%s%s%s",
      program_name,
      timeout_ms,
      (print_intermediate_solutions ? "-a ": ""),
      stop_after_n_solutions,
      (print_intermediate_solutions ? "-i ": ""),
      (free_search ? "-f " : ""),
      (print_statistics ? "-s " : ""),
      (print_ast ? "-ast " : "")
    );
    for(int i = 0; i < verbose_solving; ++i) {
      printf("-v ");
    }
    printf("-arch %s -or %" PRIu64 " -sub %d -subfactor %" PRIu64 " -stack %" PRIu64 " ", name_of_arch(arch), or_nodes, subproblems_power, subproblems_factor, stack_kb);
    if(only_global_memory) { printf("-globalmem "); }
    if(disable_simplify) { printf("-disable_simplify "); }
    if(disable_network_analysis) { printf("-disable_network_analysis "); }
    printf("-fp %s ", name_of_fixpoint(fixpoint));
    if(fixpoint == FixpointKind::WAC1) {
      printf("-wac1_threshold %" PRIu64 " ", wac1_threshold);
    }
    printf("-universe %s ", name_of_universe(universe));
    if(dump_preprocessed_tcn.size() != 0) {
      printf("-dump_preprocessed_tcn %s ", dump_preprocessed_tcn.data());
    }
    printf("-seed %" PRIu64 " ", seed);
    printf("-eps_var_order %s ", eps_var_order.data());
    printf("-eps_value_order %s ", eps_value_order.data());
    if(version.size() != 0) {
      printf("-version %s ", version.data());
    }
    if(hardware.size() != 0) {
      printf("-hardware \'%s\' ", hardware.data());
    }
    printf("-cutnodes %" PRIu64 " ", stop_after_n_nodes == std::numeric_limits<size_t>::max() ? 0 : stop_after_n_nodes);
    printf("-maxdepth %" PRIu64 " ", max_depth);
    printf("%s", problem_path.data());
  }

  CUDA const char* name_of_fixpoint(FixpointKind fixpoint) const {
    switch(fixpoint) {
      case FixpointKind::AC1:
        return "ac1";
      case FixpointKind::WAC1:
        return "wac1";
      default:
        assert(0);
        return "Unknown";
    }
  }

  CUDA const char* name_of_arch(Arch arch) const {
    switch(arch) {
      case Arch::BAREBONES:
        return "barebones";
      default:
        assert(0);
        return "Unknown";
    }
  }

  CUDA void print_mzn_statistics() const {
    printf("%%%%%%mzn-stat: problem_path=\"%s\"\n", problem_path.data());
    printf("%%%%%%mzn-stat: solver=\"Turbo\"\n");
    printf("%%%%%%mzn-stat: version=\"%s\"\n", (version.size() == 0) ? "1.3.0" : version.data());
    printf("%%%%%%mzn-stat: hardware=\"%s\"\n", (hardware.size() == 0) ? "unspecified" : hardware.data());
    printf("%%%%%%mzn-stat: arch=\"%s\"\n", name_of_arch(arch));
    printf("%%%%%%mzn-stat: fixpoint=\"%s\"\n", name_of_fixpoint(fixpoint));
    if(dump_preprocessed_tcn.size() != 0) {
      printf("%%%%%%mzn-stat: dump_preprocessed_tcn=\"%s\"\n", dump_preprocessed_tcn.data());
    }
    // printf("%%%%%%mzn-stat: subproblems_power=\"%d\"\n", subproblems_power); // do not print because it must be printed before it is modified in barebones.
    printf("%%%%%%mzn-stat: subproblems_factor=%" PRIu64 "\n", subproblems_factor);
    if(fixpoint == FixpointKind::WAC1) {
      printf("%%%%%%mzn-stat: wac1_threshold=%" PRIu64 "\n", wac1_threshold);
    }
    printf("%%%%%%mzn-stat: seed=%" PRIu64 "\n", seed);
    printf("%%%%%%mzn-stat: eps_var_order=\"%s\"\n", eps_var_order.data());
    printf("%%%%%%mzn-stat: eps_value_order=\"%s\"\n", eps_value_order.data());
    printf("%%%%%%mzn-stat: free_search=\"%s\"\n", free_search ? "yes" : "no");
    printf("%%%%%%mzn-stat: or_nodes=%" PRIu64 "\n", or_nodes);
    printf("%%%%%%mzn-stat: timeout_ms=%" PRIu64 "\n", timeout_ms);
    printf("%%%%%%mzn-stat: threads_per_block=%d\n", CUDA_THREADS_PER_BLOCK);
    printf("%%%%%%mzn-stat: stack_size=%" PRIu64 "\n", stack_kb * 1000);
    #ifdef CUDA_VERSION
      printf("%%%%%%mzn-stat: cuda_version=%d\n", CUDA_VERSION);
    #endif
    #ifdef __CUDA_ARCH__
      printf("%%%%%%mzn-stat: cuda_architecture=%d\n", __CUDA_ARCH__);
    #endif
    printf("%%%%%%mzn-stat: cutnodes=%" PRIu64 "\n", stop_after_n_nodes == std::numeric_limits<size_t>::max() ? 0 : stop_after_n_nodes);
    printf("%%%%%%mzn-stat: maxdepth=%" PRIu64 "\n", max_depth);
  }

  CUDA InputFormat input_format() const {
    if(problem_path.ends_with(".fzn")) {
      return InputFormat::FLATZINC;
    }
    else if(problem_path.ends_with(".xml")) {
      return InputFormat::XCSP3;
    }
    else if(problem_path.ends_with(".tcn")) {
      return InputFormat::TCN;
    }
    else {
      printf("ERROR: Unknown input format for the file %s [supported extensions: .xml, .fzn, .tcn].\n", problem_path.data());
      exit(EXIT_FAILURE);
    }
  }
};

void usage_and_exit(const std::string& program_name);
Configuration<battery::standard_allocator> parse_args(int argc, char** argv);

#endif
