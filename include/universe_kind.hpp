// Copyright 2026 Pierre Talbot

#ifndef TURBO_UNIVERSE_KIND_HPP
#define TURBO_UNIVERSE_KIND_HPP

#include <cassert>
#include "battery/utility.hpp"

/** The abstract universe of the variables during the solving (see `universe_selection.hpp`), from the lightest to the heaviest. */
enum class UniverseKind {
  /** 32-bit intervals with bounded arithmetic: no infinity and no overflow check. */
  B32,
  /** 32-bit intervals with infinity arithmetic: an overflow is saturated to an infinite bound. */
  INF32,
  /** 64-bit intervals with infinity arithmetic: always used during preprocessing. */
  INF64,
  /** Select the lightest universe that is sound for the instance. */
  AUTO
};

CUDA inline const char* name_of_universe(UniverseKind universe) {
  switch(universe) {
    case UniverseKind::B32: return "b32";
    case UniverseKind::INF32: return "inf32";
    case UniverseKind::INF64: return "inf64";
    case UniverseKind::AUTO: return "auto";
    default: assert(0); return "Unknown";
  }
}

#endif
