#pragma once
// PCG32 random number generator (O'Neill 2014, pcg-random.org) for device code.
#include "shaders/DeviceMath.h"

namespace gpt {

struct Pcg32 {
    uint64_t state;
    uint64_t inc;

    GPT_INLINE void seed(uint64_t initState, uint64_t initSeq) {
        state = 0u;
        inc   = (initSeq << 1u) | 1u;
        nextUint();
        state += initState;
        nextUint();
    }

    GPT_INLINE uint32_t nextUint() {
        const uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        const uint32_t xorshifted = uint32_t(((old >> 18u) ^ old) >> 27u);
        const uint32_t rot        = uint32_t(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((~rot + 1u) & 31u));
    }

    // Uniform float in [0, 1).
    GPT_INLINE float next1D() { return float(nextUint() >> 8) * (1.0f / 16777216.0f); }
    GPT_INLINE float2 next2D() {
        const float a = next1D();
        const float b = next1D();
        return make_float2(a, b);
    }
};

// Thomas Wang / murmur-style integer hash, used to decorrelate pixel seeds.
GPT_INLINE uint32_t hashU32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

GPT_INLINE Pcg32 makeRng(uint32_t pixelIndex, uint32_t sampleIndex, uint32_t frameSeed) {
    Pcg32 rng;
    const uint64_t s = (uint64_t(hashU32(pixelIndex ^ hashU32(frameSeed))) << 32) | hashU32(sampleIndex * 0x9E3779B9u + pixelIndex);
    rng.seed(s, uint64_t(pixelIndex) * 2u + 1u);
    return rng;
}

}  // namespace gpt
