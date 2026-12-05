// Copyright 2025 Pierre Talbot

#ifndef TURBO_MEMORY_GPU_HPP
#define TURBO_MEMORY_GPU_HPP

#include <algorithm>
#include <string>
#include "battery/allocator.hpp"
#include "config.hpp"

namespace bt = ::battery;

#ifdef __CUDACC__

/** Exit when the solver cannot run because of a lack of memory or resources on the GPU.
 * Nothing was found or proven, so we print the status `=====UNKNOWN=====` and exit with code 0: MiniZinc and the benchmarking tools then report the run as unknown.
 * (With a non-zero exit code, they report an error, even if the status is printed.)
 * The reason must be printed before calling this function. */
[[noreturn]] inline void exit_unknown() {
  printf("=====UNKNOWN=====\n");
  exit(EXIT_SUCCESS);
}

/** Exit with an error message if a CUDA call failed.
 * A lack of memory or resources ends the solver with the status unknown (see `exit_unknown`), any other error with a non-zero exit code.
 * We use it instead of `CUDAEX`, because a lack of memory can occur in any call (for instance, when a kernel is first loaded on the GPU). */
inline void check_cuda_error(cudaError_t err, const char* call, const char* file, int line) {
  if(err != cudaSuccess) {
    printf("%% ERROR: %s:%d: `%s` failed: %s.\n", file, line, call, cudaGetErrorString(err));
    if(err == cudaErrorMemoryAllocation || err == cudaErrorLaunchOutOfResources) {
      printf("%% The GPU might not have enough free memory, for instance because it is used by another process.\n");
      exit_unknown();
    }
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) check_cuda_error((call), #call, __FILE__, __LINE__)

/** The memory of a block is divided into components, each one allocated in its own memory pool.
 * The size of each component is measured: we run the solver on a single block until the root node is propagated (the "probe"), and read how much memory each pool used.
 * The components are listed in the order they are allocated, because during the probe they are laid out one after the other in this order.
 * To add a component, extend this enum and `component_name`.
 */
enum MemComponent : int {
  /** The store of variables (`BlockData::store`). */
  STORE,
  /** The propagators (`BlockData::iprop`). */
  PROP,
  /** The state of the search of a block: `BlockData::root_store`, `BlockData::best_store` and `BlockData::decisions`. */
  SEARCH,
  /** The arrays of the fixpoint engine. */
  FIXPOINT,
  NUM_COMPONENTS
};

CUDA inline const char* component_name(int c) {
  switch(c) {
    case STORE: return "store";
    case PROP: return "propagator";
    case SEARCH: return "search";
    case FIXPOINT: return "fixpoint";
    default: return "unknown";
  }
}

/** The components that can be stored in shared memory, by decreasing priority.
 * A component is placed in shared memory only if all the components before it are in shared memory too.
 * `SEARCH` is always stored in global memory.
 */
inline constexpr MemComponent shared_priority[] = {STORE, PROP, FIXPOINT};

/** The shared memory must be configured by hand before the kernel is launched.
 * This class records, for each component of a block, its size and whether it is stored in shared or global memory, and creates the memory pools accordingly.
 * The global memory is allocated from the host in a single array (the "arena"): it starts with the data shared by all blocks (the "grid" region, see `GridData`), followed by the global memory of each block.
 */
struct MemoryConfig {
  /** `true` while the probe is running: the sizes in `bytes` are being measured. */
  bool probing;

  /** The size of each component, measured by the probe.
   * It is `pool_allocator::used()` rounded up to a multiple of 16 bytes, so the next component starts at an address with the same alignment as in the probe.
   * Because the padding added by the pool allocator only depends on the address modulo 16, the memory used by each pool is then exactly the same as in the probe.
   */
  size_t bytes[NUM_COMPONENTS];

  /** `true` if the component is stored in shared memory, `false` if it is stored in global memory. */
  bool in_shared[NUM_COMPONENTS];

  /** The grid region holds the search strategies and the array of `BlockData`, allocated in this order (see `GridData`).
   * It is measured by the probe: `grid_fixed_bytes` does not depend on the number of blocks, and each block adds `block_data_sizeof` (the size of `BlockData`).
   * Because the array of `BlockData` is allocated last, the grid region of `n` blocks uses exactly `grid_fixed_bytes + n * block_data_sizeof` bytes. */
  size_t grid_fixed_bytes;
  size_t block_data_sizeof;

  /** The number of blocks having their memory in the arena (one during the probe). */
  size_t num_blocks;

  /** The global memory: the grid region, then block `i` owns the section `[arena + grid_bytes() + i * block_section_bytes(), arena + grid_bytes() + (i+1) * block_section_bytes())`.
   * During the probe, the grid region and the single block extend to the end of the arena. */
  unsigned char* arena;
  size_t arena_bytes;

  MemoryConfig(): probing(false), bytes{}, in_shared{}, grid_fixed_bytes(0), block_data_sizeof(0), num_blocks(0), arena(nullptr), arena_bytes(0) {}
  MemoryConfig(const MemoryConfig&) = default;
  MemoryConfig& operator=(const MemoryConfig&) = default;

  CUDA static size_t align16(size_t n) {
    return (n + 15) / 16 * 16;
  }

  /** The size of the grid region, rounded up to 16 bytes so the memory of the blocks starts at the same alignment as in the probe. */
  CUDA size_t grid_bytes() const {
    return align16(grid_fixed_bytes + num_blocks * block_data_sizeof);
  }

  /** The number of bytes of dynamic shared memory required by a block. */
  CUDA size_t shared_bytes() const {
    size_t s = 0;
    for(int c = 0; c < NUM_COMPONENTS; ++c) {
      s += in_shared[c] ? bytes[c] : 0;
    }
    return s;
  }

  /** The number of bytes of the components of a block stored in global memory: the size of the section of the block in the arena.
   * It is a multiple of 16 bytes because each `bytes[c]` is. */
  CUDA size_t block_section_bytes() const {
    size_t s = 0;
    for(int c = 0; c < NUM_COMPONENTS; ++c) {
      s += in_shared[c] ? 0 : bytes[c];
    }
    return s;
  }

  /** The number of bytes of global memory required by a block: its `BlockData` in the grid region and its section of the arena. */
  CUDA size_t bytes_per_block_in_global_mem() const {
    return block_data_sizeof + block_section_bytes();
  }

  /** The offset of the component `c` in the memory it is stored in: the components before `c` stored in the same memory come first. */
  CUDA size_t offset(int c) const {
    size_t o = 0;
    for(int i = 0; i < c; ++i) {
      o += in_shared[i] == in_shared[c] ? bytes[i] : 0;
    }
    return o;
  }

  /** Create the memory pool of the component `c` for the current block.
   * During the probe, the components before `c` have already been measured, and the pool of `c` extends from the end of the previous component to the end of the arena.
   * \param shared_mem The dynamic shared memory of the block, aligned on 16 bytes.
   */
  __device__ bt::pool_allocator make_pool(int c, unsigned char* shared_mem) const {
    size_t o = offset(c);
    if(in_shared[c]) {
      return bt::pool_allocator(shared_mem + o, bytes[c]);
    }
    else if(probing) {
      assert(blockIdx.x == 0);
      return bt::pool_allocator(arena + grid_bytes() + o, arena_bytes - grid_bytes() - o);
    }
    else {
      return bt::pool_allocator(arena + grid_bytes() + blockIdx.x * block_section_bytes() + o, bytes[c]);
    }
  }

  /** Create the memory pool of the grid region, at the beginning of the arena.
   * During the probe, it extends to the end of the arena. */
  __device__ bt::pool_allocator make_grid_pool() const {
    return bt::pool_allocator(arena, probing ? arena_bytes : grid_bytes());
  }

  /** During the probe, measure the grid region once the search strategies and the array of `BlockData` (of a single block) are allocated. */
  __device__ void record_grid(const bt::pool_allocator& pool, size_t block_data_size) {
    if(probing) {
      block_data_sizeof = block_data_size;
      grid_fixed_bytes = pool.used() - block_data_size;
    }
  }

  /** During the probe, measure the memory of the component `c` once all its data is allocated. */
  __device__ void record(int c, const bt::pool_allocator& pool) {
    if(probing) {
      bytes[c] = align16(pool.used());
    }
  }

  /** The arena of the probe holds a single block whose size we do not know yet.
   * If the GPU supports concurrent managed memory, the arena is managed memory spanning the whole free memory: managed memory is only committed when it is touched, so only the memory actually used by the block is consumed.
   * Otherwise, managed memory is not demand-paged and we allocate half of the free global memory (halving again if it fails).
   */
  void allocate_probe_arena() {
    size_t free_mem, total_mem;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    int concurrent_managed = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&concurrent_managed, cudaDevAttrConcurrentManagedAccess, 0));
    void* mem = nullptr;
    if(concurrent_managed) {
      arena_bytes = free_mem;
      if(cudaMallocManaged(&mem, arena_bytes) != cudaSuccess) {
        printf("%% ERROR: Could not allocate the memory to measure the memory footprint of a block.\n");
        exit_unknown();
      }
    }
    else {
      arena_bytes = free_mem / 2;
      while(cudaMalloc(&mem, arena_bytes) != cudaSuccess) {
        cudaGetLastError(); // Reset the error.
        arena_bytes /= 2;
        if(arena_bytes == 0) {
          printf("%% ERROR: Could not allocate the memory to measure the memory footprint of a block.\n");
          exit_unknown();
        }
      }
    }
    arena = static_cast<unsigned char*>(mem);
    probing = true;
    num_blocks = 1;
    grid_fixed_bytes = 0;
    block_data_sizeof = 0;
    for(int c = 0; c < NUM_COMPONENTS; ++c) {
      bytes[c] = 0;
      in_shared[c] = false;
    }
  }

  /** The global memory required by `n` blocks, including the grid region.
   * It is equal to `grid_bytes() + n * block_section_bytes()` (with `num_blocks = n`) because `block_section_bytes()` is a multiple of 16 bytes. */
  size_t arena_bytes_for(size_t n) const {
    return align16(grid_fixed_bytes + n * bytes_per_block_in_global_mem());
  }

  /** Allocate the global memory of `n` blocks.
   * \return `false` if the allocation failed (e.g., not enough free memory). */
  bool allocate_arena(size_t n) {
    void* mem = nullptr;
    size_t bytes_needed = arena_bytes_for(n);
    if(cudaMalloc(&mem, bytes_needed) != cudaSuccess) {
      cudaGetLastError(); // Reset the error.
      return false;
    }
    arena = static_cast<unsigned char*>(mem);
    arena_bytes = bytes_needed;
    num_blocks = n;
    probing = false;
    return true;
  }

  void free_arena() {
    if(arena != nullptr) {
      CUDA_CHECK(cudaFree(arena));
    }
    arena = nullptr;
    arena_bytes = 0;
  }

  void set_all_global() {
    for(int c = 0; c < NUM_COMPONENTS; ++c) {
      in_shared[c] = false;
    }
  }

  /** Place as many components as possible in shared memory, following `shared_priority`, while keeping `blocks_per_sm` blocks resident on each SM.
   * `cudaOccupancyAvailableDynamicSMemPerBlock` gives the dynamic shared memory available per block, taking into account the static shared memory of the kernel and the shared memory reserved by the driver for each block.
   * It also configures the kernel to accept this amount of dynamic shared memory.
   */
  void place_in_shared(const void* kernel, int verbose, int blocks_per_sm, int threads_per_block) {
    set_all_global();
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    int optin_per_block = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&optin_per_block, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    int reserved_per_block = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&reserved_per_block, cudaDevAttrReservedSharedMemoryPerBlock, 0));
    size_t max_dynamic_per_block = static_cast<size_t>(optin_per_block) - attr.sharedSizeBytes;
    // Lift the default limit (48KB) on dynamic shared memory, so it does not cap the available memory computed below.
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic_per_block));
    size_t available = 0;
    CUDA_CHECK(cudaOccupancyAvailableDynamicSMemPerBlock(&available, kernel, blocks_per_sm, threads_per_block));
    available = std::min(available, max_dynamic_per_block);
    if(verbose >= 1) {
      printf("%% shared memory per block: available=%zu, optin=%d, reserved=%d, static=%zu (blocks_per_sm=%d)\n",
        available, optin_per_block, reserved_per_block, attr.sharedSizeBytes, blocks_per_sm);
    }
    int placed[NUM_COMPONENTS];
    int num_placed = 0;
    size_t used = 0;
    for(MemComponent c : shared_priority) {
      // An empty component does not need any memory, its location does not matter.
      if(bytes[c] == 0) {
        continue;
      }
      if(used + bytes[c] > available) {
        break;
      }
      used += bytes[c];
      in_shared[c] = true;
      placed[num_placed++] = c;
    }
    /** Normally, the occupancy is guaranteed by `cudaOccupancyAvailableDynamicSMemPerBlock`, but we double-check, and move components back to global memory if needed. */
    while(true) {
      CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes()));
      int resident_blocks = 0;
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident_blocks, kernel, threads_per_block, shared_bytes()));
      if(resident_blocks >= blocks_per_sm || num_placed == 0) {
        break;
      }
      if(verbose >= 1) {
        printf("%% INFO: %s does not fit in shared memory with %d blocks per SM, it is moved to global memory.\n", component_name(placed[num_placed-1]), blocks_per_sm);
      }
      in_shared[placed[--num_placed]] = false;
    }
  }

  template <class Config, class Stat>
  void print_mzn_statistics(const Config& config, const Stat& stats) const {
    std::string configuration;
    for(int c = 0; c < NUM_COMPONENTS; ++c) {
      if(in_shared[c] && bytes[c] > 0) {
        configuration += (configuration.empty() ? "" : "+");
        configuration += component_name(c);
      }
    }
    stats.print_stat("memory_configuration", configuration.empty() ? "global" : configuration.c_str());
    stats.print_memory_statistics(config.verbose_solving, "shared_mem", shared_bytes());
    stats.print_memory_statistics(config.verbose_solving, "grid_mem", grid_bytes());
    for(int c = 0; c < NUM_COMPONENTS; ++c) {
      std::string key = std::string(component_name(c)) + "_mem";
      stats.print_memory_statistics(config.verbose_solving, key.c_str(), bytes[c]);
    }
    stats.print_mzn_end_stats();
  }
};

/** Exit with an error message if the last kernel could not be launched.
 * A kernel launch does not return an error: it must be retrieved with `cudaGetLastError()`, and `cudaDeviceSynchronize()` does not report a kernel that was never launched.
 * If the kernel could not be launched by lack of memory or resources, the status is unknown (see `exit_unknown`), otherwise it is an error.
 * Must be called right after each kernel launch. */
inline void check_kernel_launch(const char* kernel_name) {
  cudaError_t err = cudaGetLastError();
  if(err != cudaSuccess) {
    printf("%% ERROR: The CUDA kernel `%s` could not be launched: %s.\n", kernel_name, cudaGetErrorString(err));
    if(err == cudaErrorLaunchOutOfResources || err == cudaErrorMemoryAllocation) {
      printf("%% The GPU might not have enough free memory, for instance because it is used by another process.\n");
      exit_unknown();
    }
    exit(EXIT_FAILURE);
  }
}

template <class T>
__global__ void gpu_sizeof_kernel(size_t* size) {
  *size = sizeof(T);
}

template <class T>
size_t gpu_sizeof() {
  auto s = bt::make_unique<size_t, bt::managed_allocator>();
  gpu_sizeof_kernel<T><<<1, 1>>>(s.get());
  check_kernel_launch("gpu_sizeof_kernel");
  CUDA_CHECK(cudaDeviceSynchronize());
  return *s;
}

void check_support_managed_memory() {
  int attr = 0;
  int dev = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&attr, cudaDevAttrManagedMemory, dev));
  if (!attr) {
    std::cerr << "The GPU does not support managed memory." << std::endl;
    exit(EXIT_FAILURE);
  }
}

void check_support_concurrent_managed_memory() {
  int attr = 0;
  int dev = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&attr, cudaDevAttrConcurrentManagedAccess, dev));
  if (!attr) {
#ifdef NO_CONCURRENT_MANAGED_MEMORY
    printf("%% WARNING: The GPU does not support concurrent access to managed memory, hence we fall back on pinned memory.\n");
  /** Set cudaDeviceMapHost to allow cudaMallocHost() to allocate pinned memory
   * for concurrent access between the device and the host. It must be called
   * early, before any CUDA management functions, so that we can fall back to
   * using the pinned_allocator instead of the managed_allocator.
   * This is required on Windows, WSL, macOS, and NVIDIA GRID.
   * See also PR #18.
   */
    unsigned int flags = 0;
    CUDA_CHECK(cudaGetDeviceFlags(&flags));
    flags |= cudaDeviceMapHost;
    CUDA_CHECK(cudaSetDeviceFlags(flags));
#else
    printf("%% To run Turbo on this GPU you need to build Turbo with the option NO_CONCURRENT_MANAGED_MEMORY.\n");
    exit(EXIT_FAILURE);
#endif
  }
}

/** Wait the solving ends because of a timeout, CTRL-C or because the kernel finished. */
template<class CP, class Timepoint>
bool wait_solving_ends(cuda::std::atomic_flag& stop, CP& root, const Timepoint& start) {
  cudaEvent_t event;
  cudaEventCreateWithFlags(&event,cudaEventDisableTiming);
  cudaEventRecord(event);
  while(!must_quit(root) && check_timeout(root, start) && cudaEventQuery(event) == cudaErrorNotReady) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if(cudaEventQuery(event) == cudaErrorNotReady) {
    stop.test_and_set();
    root.prune();
    return true;
  }
  else {
    cudaError error = cudaDeviceSynchronize();
    if(error == cudaErrorIllegalAddress) {
      printf("%% ERROR: CUDA kernel failed due to an illegal memory access. This might be due to a stack overflow because it is too small. Try increasing the stack size with the options -stack. If it does not work, please report it as a bug.\n");
      exit(EXIT_FAILURE);
    }
    CUDA_CHECK(error);
    return false;
  }
}

#endif
#endif
