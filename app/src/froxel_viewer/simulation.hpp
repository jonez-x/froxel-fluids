#pragma once

#include "render/froxel_renderer.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>

namespace ff::viewer {

enum class Mode { U, W, HA, HB };
enum class SimulationPreset { Comparison, HighResolutionHB };

class Simulation {
public:
    static constexpr float referenceStep = 1.0f / 60.0f;
    Simulation(const gpu::GpuContext& ctx, uint32_t width, uint32_t height, float timestep = referenceStep,
               SimulationPreset preset = SimulationPreset::Comparison, float quality = 1.0f);
    ~Simulation();

    void step();
    void setObstacles(bool enabled);
    bool orbitLeft(float deltaAzimuth, float deltaElevation);  // radians
    bool zoomLeft(float wheelDelta);
    float leftZoom() const;
    bool resumeLeftOrbit();
    bool isLeftOrbitManual() const;
    void draw(Mode mode, const render::RenderSettings& settings);
    const render::RenderTarget& image(unsigned cameraIndex) const;
    uint32_t frame() const;
    uint32_t slices() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

inline render::RenderSettings presentationSettings() {
    return {.extinction = 1.15f, .showFloor = true, .singleScattering = true,
            .studioBackdrop = true, .densityRelief = true, .outletCenter = {-0.35f, 0.0f},
            .outletRadius = 0.62f, .solids = {}};
}

class PlaybackClock {
public:
    static constexpr double timestep = 1.0 / 24.0;

    double untilNextStep(double now) const {
        if (previous_ < 0.0) return 0.0;
        return std::max(0.0, timestep - pending_ - std::max(0.0, now - previous_));
    }

    void reset() { *this = {}; }

    unsigned steps(double now, bool running, bool singleStep) {
        if (!running) {
            reset();
            return singleStep ? 1u : 0u;
        }
        // Limit catch-up to two steps after a stall.
        if (previous_ >= 0.0)
            pending_ = std::min(2.0 * timestep, pending_ + std::max(0.0, now - previous_));
        previous_ = now;
        const auto count = static_cast<unsigned>(pending_ / timestep);
        pending_ -= count * timestep;
        return count;
    }

private:
    double previous_ = -1.0, pending_ = 0.0;
};

} //namespace ff::viewer
