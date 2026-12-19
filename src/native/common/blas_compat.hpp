#pragma once

// Vendor headers manage their own C linkage. Accelerate also includes C++
// templates, so it must not be wrapped in an extern "C" block.
#if defined(GWLDCORE_USE_MKL_CBLAS)
// ---- Intel MKL (Linux/Intel) ----
  #include <mkl_cblas.h>

#elif defined(__APPLE__) && defined(GWLDCORE_USE_ACCELERATE)
// ---- Apple Accelerate (macOS) ----
// CMake should define ACCELERATE_NEW_LAPACK to avoid deprecation warnings.
  #include <Accelerate/Accelerate.h>

#elif defined(GWLDCORE_USE_BLIS)
// ---- Upstream BLIS, using the attested installed header directly ----
  #include <blis/cblas.h>

#elif defined(GWLDCORE_USE_GENERIC_CBLAS)
// ---- Generic CBLAS (OpenBLAS / Netlib) ----
  #include <cblas.h>

#else
// ---- Fallback heuristics ----
  #if defined(__APPLE__)
    #include <Accelerate/Accelerate.h>
  #else
    #include <cblas.h>
  #endif
#endif

// ---- 32-bit BLAS integers (LP64) ----
// Every native BLAS call passes int dimensions. A 64-bit-integer (ILP64)
// library would read them as 64-bit values, so refuse such headers here and
// such a library at import (a different libopenblas can be picked up at run
// time through the loader path).
#if defined(MKL_ILP64) || defined(OPENBLAS_USE64BITINT)
  #error "SUMMIT needs a 32-bit-integer (LP64) BLAS; the BLAS header selects ILP64"
#endif

#include <cstring>
#include <stdexcept>
#include <string>

#if defined(GWLDCORE_USE_OPENBLAS)
extern "C" char* openblas_get_config(void);
#endif

inline void summit_require_lp64_blas_runtime() {
#if defined(GWLDCORE_USE_OPENBLAS)
    const char* config = openblas_get_config();
    if (config != nullptr && std::strstr(config, "USE64BITINT") != nullptr) {
        throw std::runtime_error(
            std::string("SUMMIT needs a 32-bit-integer (LP64) OpenBLAS, but the "
                        "loaded library is ILP64: ") + config);
    }
#endif
}
