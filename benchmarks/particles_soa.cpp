// Hand-tuned C++: separate aligned arrays, __restrict pointers, a vectorization pragma and batches that fit in the cache.
// Same math as particles_simd.apx.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

constexpr size_t COUNT = 100000;

alignas(64) static float x[COUNT], y[COUNT], z[COUNT], vx[COUNT], vy[COUNT], vz[COUNT], mass[COUNT];

static float scatter(uint64_t seed) {
    return static_cast<float>((seed * 2654435769u) % 4294967296u) / 4294967296.0f;
}

static void setup() {
    for (size_t i = 0; i < COUNT; i++) {
        x[i] = scatter(i * 4) * 4.0f - 2.0f;
        y[i] = scatter(i * 4 + 1) * 4.0f - 2.0f;
        z[i] = scatter(i * 4 + 2) * 0.4f - 0.2f;
        mass[i] = scatter(i * 4 + 3) + 0.5f;
        vx[i] = -y[i] * 0.5f;
        vy[i] = x[i] * 0.5f;
        vz[i] = 0.0f;
    }
}

float step(float* __restrict px, float* __restrict py, float* __restrict pz, float* __restrict pvx,
           float* __restrict pvy, float* __restrict pvz, const float* __restrict pmass, size_t count, float dt) {
    float* x = static_cast<float*>(__builtin_assume_aligned(px, 64));
    float* y = static_cast<float*>(__builtin_assume_aligned(py, 64));
    float* z = static_cast<float*>(__builtin_assume_aligned(pz, 64));
    float* vx = static_cast<float*>(__builtin_assume_aligned(pvx, 64));
    float* vy = static_cast<float*>(__builtin_assume_aligned(pvy, 64));
    float* vz = static_cast<float*>(__builtin_assume_aligned(pvz, 64));
    const float* mass = static_cast<const float*>(__builtin_assume_aligned(pmass, 64));

    float energy = 0.0f;
// Without this, clang may not reorder the float sum, and the whole loop stays scalar.
#pragma clang loop vectorize(enable)
    for (size_t i = 0; i < count; i++) {
        float r2 = x[i] * x[i] + y[i] * y[i] + z[i] * z[i] + 0.01f;
        float inv = 1.0f / std::sqrt(r2);
        float pull = inv * inv * inv * dt;
        vx[i] -= x[i] * pull;
        vy[i] -= y[i] * pull;
        vz[i] -= z[i] * pull;
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        z[i] += vz[i] * dt;
        energy += mass[i] * (0.5f * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]) - inv);
    }
    return energy;
}

int main() {
    setup();

    double energy = 0.0;
    // No particle depends on another one, so each batch can do all its steps before the next one starts.
    constexpr size_t BATCH = 512;
    for (size_t b = 0; b < COUNT; b += BATCH) {
        for (int i = 0; i < 2000; i++) {
            energy += step(x + b, y + b, z + b, vx + b, vy + b, vz + b, mass + b, std::min(BATCH, COUNT - b), 0.001f);
        }
    }

    double spread = 0.0;
    for (size_t i = 0; i < COUNT; i++) {
        spread += x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
    }
    std::printf("%.15g\n%.15g\n", energy, spread);
}
