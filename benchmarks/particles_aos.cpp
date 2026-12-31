// Idiomatic C++: a std::vector of structs. Same math as particles_simd.apx.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Particle {
    float x, y, z, vx, vy, vz, mass;
};

static float scatter(uint64_t seed) {
    return static_cast<float>((seed * 2654435769u) % 4294967296u) / 4294967296.0f;
}

static std::vector<Particle> setup(size_t count) {
    std::vector<Particle> particles(count);
    for (size_t i = 0; i < count; i++) {
        float x = scatter(i * 4) * 4.0f - 2.0f;
        float y = scatter(i * 4 + 1) * 4.0f - 2.0f;
        float z = scatter(i * 4 + 2) * 0.4f - 0.2f;
        float mass = scatter(i * 4 + 3) + 0.5f;
        particles[i] = {x, y, z, -y * 0.5f, x * 0.5f, 0.0f, mass};
    }
    return particles;
}

float step(std::vector<Particle>& particles, float dt) {
    float energy = 0.0f;
    for (Particle& p : particles) {
        float r2 = p.x * p.x + p.y * p.y + p.z * p.z + 0.01f;
        float inv = 1.0f / std::sqrt(r2);
        float pull = inv * inv * inv * dt;
        p.vx -= p.x * pull;
        p.vy -= p.y * pull;
        p.vz -= p.z * pull;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        energy += p.mass * (0.5f * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz) - inv);
    }
    return energy;
}

int main() {
    std::vector<Particle> particles = setup(100000);

    double energy = 0.0;
    for (int i = 0; i < 2000; i++) {
        energy += step(particles, 0.001f);
    }

    double spread = 0.0;
    for (const Particle& p : particles) {
        spread += p.x * p.x + p.y * p.y + p.z * p.z;
    }
    std::printf("%.15g\n%.15g\n", energy, spread);
}
