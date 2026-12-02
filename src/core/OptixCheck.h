#pragma once
// Error-checking helpers for OptiX host API calls (host C++ only).
#include "core/CudaCheck.h"

#include <optix.h>
#include <optix_stubs.h>

namespace gpt {

[[noreturn]] inline void throwOptixError(OptixResult r, const char* expr, const char* file, int line) {
    std::ostringstream os;
    os << "OptiX error " << optixGetErrorName(r) << " (" << optixGetErrorString(r) << ")\n  at " << file << ":"
       << line << "\n  in: " << expr;
    throw std::runtime_error(os.str());
}

}  // namespace gpt

#define OPTIX_CHECK(expr)                                                  \
    do {                                                                   \
        OptixResult _r = (expr);                                           \
        if (_r != OPTIX_SUCCESS) ::gpt::throwOptixError(_r, #expr, __FILE__, __LINE__); \
    } while (0)

// For calls that return a compile/link log (optixModuleCreate, optixPipelineCreate, ...).
#define OPTIX_CHECK_LOG(expr)                                              \
    do {                                                                   \
        char   log[4096];                                                  \
        size_t sizeof_log = sizeof(log);                                   \
        OptixResult _r = (expr);                                           \
        if (_r != OPTIX_SUCCESS) {                                         \
            std::string _msg = std::string(#expr) + "\nLog:\n" + log;      \
            ::gpt::throwOptixError(_r, _msg.c_str(), __FILE__, __LINE__);  \
        }                                                                  \
    } while (0)
