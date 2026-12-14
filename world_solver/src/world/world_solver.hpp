// GPU world solver (W1): smoke on a MAC grid (Stam 1999, Fedkiw 2001).
// One step per frame, independent of the number of cameras:
//   sources -> forces (buoyancy, vorticity confinement, source velocity, impulses)
//   -> advect velocity -> divergence -> Jacobi pressure (N iterations) -> project
//   -> advect density / temperature -> vorticity (for the next step and for the turbulence synthesis)
// Every pass reads one texture set and writes another (ping-pong); one compute pass per kernel.
// Walls of the box are closed and free-slip.
#pragma once

#include "gpu/compute.hpp"
#include "gpu/solids.hpp"
#include "gpu/timer.hpp"
#include "world/world_volumes.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ff::world {

struct SolverSettings {
    uint32_t n = 64;                        // cells per axis (2 .. 255)
    float cellSize = 0.25f;                 // m
    glm::vec3 origin{-8.0f, 0.0f, -8.0f};   // lower corner of the box
    float dt = 1.0f / 60.0f;                // s, fixed
    int pressureIterations = 40;            // Jacobi iterations per step (warm-started)
    float buoyancyTemperature = 2.0f;       // m/s^2 per unit temperature
    float buoyancyDensity = 0.1f;           // m/s^2 per unit density (smoke weight)
    float vorticityConfinement = 0.3f;      // epsilon
    float densityDissipation = 0.0f;        // 1/s
    float temperatureDissipation = 0.5f;    // 1/s
    bool macCormackScalars = false;         // bounded predictor-corrector for density and temperature
    float topAbsorption = 0.0f;             // maximum tracer decay (1/s) in the upper third of the box
};

struct SmokeSource {
    glm::vec3 center{0.0f};
    float radius = 1.0f;
    float density = 1.0f;       // per second at the center
    float temperature = 1.0f;   // per second at the center
    glm::vec3 velocity{0.0f};   // used if setsVelocity
    bool setsVelocity = false;
};

// One-shot velocity kick (explosion, shot), applied in the next step.
struct Impulse {
    glm::vec3 center{0.0f};
    float radius = 1.0f;
    glm::vec3 velocity{0.0f};  // added at the center, smooth falloff to the radius
};

class WorldSolver {
public:
    static constexpr int maxSources = 8;
    static constexpr int maxImpulses = 8;

    WorldSolver(const gpu::GpuContext& ctx, const SolverSettings& settings);
    ~WorldSolver();
    WorldSolver(const WorldSolver&) = delete;
    WorldSolver& operator=(const WorldSolver&) = delete;

    const SolverSettings& settings() const;
    void setSettings(const SolverSettings& settings);  // same n, cellSize and origin

    void setSources(std::span<const SmokeSource> sources);  // at most maxSources
    void addImpulse(const Impulse& impulse);                 // at most maxImpulses per step
    // Solid obstacles (gpu/solids.hpp), at most gpu::maxSolids, replaced on every call. A cell whose center
    // lies inside a solid is solid: no smoke, flow cannot pass, and its faces move with the solid's velocity.
    void setSolids(std::span<const gpu::Solid> solids);

    // One time step: all passes in one submission, then the outputs in volumes() are updated.
    void step(gpu::GpuTimer* timer = nullptr);
    uint64_t frame() const;

    // Density (cells), velocity (MAC faces, macFaceGeometry), vorticity magnitude (cells).
    // The textures stay the same objects for the solver's lifetime.
    const WorldVolumes& volumes() const;

    // State access for tests, scenes and debugging. Arrays are x fastest; face arrays of axis a have
    // n + 1 samples along a. Setting velocity also recomputes the vorticity outputs.
    void reset();
    void setScalars(std::span<const float> density, std::span<const float> temperature);
    void setVelocity(std::span<const float> u, std::span<const float> v, std::span<const float> w);
    std::vector<float> readTemperature() const;
    std::vector<float> readDivergence() const;  // of the current velocity (runs one divergence pass)

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ff::world
