#pragma once
// Error-checking helpers for CUDA runtime calls (usable from .cpp and .cu files).
#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace gpt {

[[noreturn]] inline void throwCudaError(cudaError_t e, const char* expr, const char* file, int line) {
    std::ostringstream os;
    os << "CUDA error " << cudaGetErrorName(e) << " (" << cudaGetErrorString(e) << ")\n  at " << file << ":" << line
       << "\n  in: " << expr;
    throw std::runtime_error(os.str());
}

}  // namespace gpt

#define CUDA_CHECK(expr)                                                   \
    do {                                                                   \
        cudaError_t _e = (expr);                                           \
        if (_e != cudaSuccess) ::gpt::throwCudaError(_e, #expr, __FILE__, __LINE__); \
    } while (0)

#define CUDA_SYNC_CHECK()                                                  \
    do {                                                                   \
        CUDA_CHECK(cudaDeviceSynchronize());                               \
        CUDA_CHECK(cudaGetLastError());                                    \
    } while (0)
