#include "simulation.hpp"

#include "../detail_density.hpp"
#include "detail/gpu_turbulence.hpp"
#include "world/world_solver.hpp"
#include "world/froxel_world.hpp"

#include <glm/gtc/noise.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ff::viewer {
namespace {

constexpr unsigned cameraCount = 2;
constexpr glm::vec3 plumeCenter{-0.35f, 0.33f, 0.0f};

struct Resolution {
    uint32_t worldN;
    camera::FroxelGrid grid;
};

Resolution scaled(SimulationPreset preset, float quality, uint32_t width, uint32_t height) {
    if (!width || !height) throw std::invalid_argument("camera image dimensions must be positive");
    if (!std::isfinite(quality) || quality < 0.25f || quality > 3.0f)
        throw std::invalid_argument("simulation quality must be in 0.25..3");
    const auto scale = [quality](float n) { return std::max(8u, uint32_t(std::lround(n * quality))); };
    const bool compare = preset == SimulationPreset::Comparison;
    const auto rows = scale(compare ? 72 : 112);
    // Match the horizontal sampling to the fixed vertical field of view.
    const auto columns = uint32_t(std::round(std::clamp(double(rows) * width / height, 8.0, 256.0)));
    return {scale(compare ? 48 : 80), {columns, rows, scale(compare ? 52 : 72)}};
}

uint32_t uniformResolution(const Resolution& resolution) {
    const auto& [n, grid] = resolution;
    const double cells = double(n) * n * n + double(cameraCount) * grid.nx * grid.ny * grid.nz;
    return std::min<uint32_t>(255, uint32_t(std::lround(std::cbrt(cells))));
}

world::SolverSettings previewSettings(uint32_t n, float timestep) {
    if (!std::isfinite(timestep) || timestep <= 0.0f)
        throw std::invalid_argument("simulation timestep must be positive and finite");
    return {.n = n, .cellSize = 11.0f / float(n), .origin = {-5.5f, 0.0f, -5.5f},
            .dt = timestep, .pressureIterations = 18, .vorticityConfinement = 1.65f,
            .densityDissipation = 0.30f, .temperatureDissipation = 0.8f,
            .macCormackScalars = true, .topAbsorption = 10.0f};
}

float initialSmoke(glm::vec3 p) {
    if (p.y > 7.0f || std::abs(p.x) > 4.0f || std::abs(p.z) > 3.7f) return 0.0f;
    const glm::vec3 q = p * 0.83f;
    const glm::vec3 warp(glm::simplex(q + 1.7f), glm::simplex(q - 4.1f), glm::simplex(q + 8.6f));
    const glm::vec3 v = p + (0.12f + 0.095f * p.y) * warp;
    const float height = std::max(v.y, 0.0f);
    const glm::vec2 base(plumeCenter.x, plumeCenter.z);
    const glm::vec2 center(base.x + 0.19f * height + 0.14f * height * std::sin(1.45f * height),
                           base.y + 0.12f * height * std::sin(1.18f * height));
    const glm::vec2 lateral = glm::vec2(v.x, v.z) - center;
    const float radius = 0.39f + 0.17f * height;
    const float core = (1.0f - glm::smoothstep(0.45f, 1.14f, glm::length(lateral) / radius)) *
                       (1.0f - glm::smoothstep(3.8f, 5.55f, height));
    const glm::vec3 cap = v - glm::vec3(0.82f, 4.75f, 0.1f);
    const float ringDistance = glm::length(glm::vec2(
        glm::length(glm::vec2(cap.x, 1.08f * cap.z)) - 1.23f,
        0.85f * (cap.y + 0.32f * cap.x - 0.22f * cap.z)));
    const float roll = 1.0f - glm::smoothstep(0.21f, 0.79f, ringDistance);
    const float folds = 0.80f + 0.35f * glm::simplex(p * 1.52f) + 0.17f * glm::simplex(p * 3.1f);
    const float foot = (1.0f - glm::smoothstep(0.31f, 0.72f, glm::distance(glm::vec2(p.x, p.z), base))) *
                       (1.0f - glm::smoothstep(0.05f, 0.52f, p.y));
    return std::max(1.8f * foot, (1.35f * core + 1.05f * roll) * folds);
}

std::array<world::SmokeSource, 5> plumeSources(float time) {
    std::array<world::SmokeSource, 5> sources;
    const float phase = 4.4f * time + 0.7f * std::sin(1.7f * time);
    const float swirl = 0.9f * std::sin(1.65f * time + 0.4f);
    for (unsigned i = 0; i < 3; ++i) {
        const float angle = float(i) * 2.0943951f;
        const float x = std::cos(angle), z = std::sin(angle);
        const float pulse = 0.5f + 0.5f * std::sin(phase + 0.95f * i);
        const float radial = 0.35f + 1.55f * pulse;
        sources[i] = {.center = plumeCenter + glm::vec3(0.34f * x, 0.0f, 0.34f * z), .radius = 0.70f,
                      .density = 1.5f + 10.5f * pulse * pulse, .temperature = 2.0f + 5.0f * pulse,
                      .velocity = {radial * x - swirl * z, 1.5f + 2.4f * pulse, radial * z + swirl * x},
                      .setsVelocity = true};
    }
    sources[3] = {.center = {-0.78f, 2.65f, 0.48f + 0.49f * std::sin(0.97f * time)}, .radius = 1.8f,
                  .density = 0.0f, .temperature = 0.0f,
                  .velocity = {1.55f + 0.55f * std::sin(1.53f * time), 1.0f, 1.1f * std::cos(1.18f * time)},
                  .setsVelocity = true};
    sources[4] = {.center = {0.95f + 0.51f * std::cos(0.81f * time), 4.75f, -0.37f}, .radius = 2.05f,
                  .density = 0.0f, .temperature = 0.0f,
                  .velocity = {-1.6f, 1.2f + std::sin(1.35f * time), -0.95f * std::sin(1.02f * time)},
                  .setsVelocity = true};
    return sources;
}

std::vector<gpu::Solid> obstacleSet(float t) {
    std::vector<gpu::Solid> solids{gpu::Solid::sphere({-0.2f, 3.3f, 0.0f}, 0.85f, 0.80f)};
    constexpr float speed = 3.2f, lane = 0.2f;
    const float cx = -8.5f + speed * std::fmod(t, 10.0f);
    if (cx >= 9.5f) return solids;

    const glm::vec3 v{speed, 0.0f, 0.0f};
    solids.push_back(gpu::Solid::box({cx, 0.62f, lane}, {2.45f, 0.31f, 0.93f}, 0.24f, v, 0.55f));
    solids.push_back(gpu::Solid::ellipsoid({cx - 0.30f, 1.08f, lane}, {1.30f, 0.46f, 0.76f}, v, 0.20f));
    for (float dx : {-1.5f, 1.5f})
        for (float dz : {-0.86f, 0.86f})
            solids.push_back(gpu::Solid::box({cx + dx, 0.34f, lane + dz}, {0.34f, 0.34f, 0.20f}, 0.18f, v, 0.03f));
    return solids;
}

constexpr float leftHorizontalRadius = 10.5f;
constexpr float leftEyeHeight = 2.85f;

camera::Camera plumeCamera(float angle, float radius, float height, float zoom, float sourceY = 0.60f) {
    const float tanHalfFov = std::tan(glm::radians(28.0f)) / zoom;
    const float offset = (2.0f * sourceY - 1.0f) / std::max(zoom, 1.0f);
    const float pitch = std::atan2(plumeCenter.y - height, radius) + std::atan(offset * tanHalfFov);
    return {.position = {plumeCenter.x + radius * std::sin(angle), height, plumeCenter.z + radius * std::cos(angle)},
            .yaw = -angle, .pitch = pitch, .fovY = 2.0f * std::atan(tanHalfFov), .zNear = 4.6f, .zFar = 17.0f};
}

struct LeftOrbit {
    double azimuth, elevation;
    static double radius() {
        return std::hypot(double(leftHorizontalRadius), double(leftEyeHeight - plumeCenter.y));
    }

    camera::Camera camera(float zoom) const {
        return plumeCamera(float(azimuth), float(radius() * std::cos(elevation)),
                           plumeCenter.y + float(radius() * std::sin(elevation)), zoom);
    }
};

void preparePlume(world::WorldSolver& solver) {
    const auto& settings = solver.settings();
    const auto n = settings.n;
    std::vector<float> density(size_t(n) * n * n), temperature(density.size());
    size_t index = 0;
    for (uint32_t z = 0; z < n; ++z)
        for (uint32_t y = 0; y < n; ++y)
            for (uint32_t x = 0; x < n; ++x, ++index) {
                const auto p = settings.origin + (glm::vec3(x, y, z) + 0.5f) * settings.cellSize;
                density[index] = initialSmoke(p);
                temperature[index] = density[index] * (2.4f / (1.0f + 0.32f * p.y));
            }
    solver.setScalars(density, temperature);
}

struct ComparisonFields {
    ComparisonFields(const gpu::GpuContext& ctx, gpu::Extent3D size)
        : uniformDensity(ctx, size, "uniform reference froxels"), stateless(ctx, size, "regenerated density") {}
    gpu::FloatVolume uniformDensity, stateless;
};

struct UniformReference {
    UniformReference(const gpu::GpuContext& ctx, const world::SolverSettings& settings)
        : world(ctx, settings), sampler(ctx) {}
    world::WorldSolver world;
    gpu::FroxelDensityBatch sampler;
};

struct View {
    View(const gpu::GpuContext& ctx, const camera::FroxelGrid& grid, uint32_t width, uint32_t height, bool compare)
        : fields(ctx, grid), detail(ctx, grid),
          previous(ctx, fields.density.size(), "previous detail"),
          scratch(ctx, fields.density.size(), "temporary detail"),
          fine(ctx, fields.density.size(), "transported density"), target(ctx, width, height) {
        if (compare) comparison.emplace(ctx, fields.density.size());
    }

    const gpu::FloatVolume& density(Mode mode) const {
        switch (mode) {
            case Mode::U: return comparison.value().uniformDensity;
            case Mode::W: return fields.density;
            case Mode::HA: return comparison.value().stateless;
            case Mode::HB: return fine;
        }
        throw std::invalid_argument("unknown smoke configuration");
    }

    camera::Camera camera;
    world::FroxelWorldFields fields;
    std::optional<ComparisonFields> comparison;
    detail::FroxelDetail detail;
    camera::CameraHistory history;
    gpu::FloatVolume previous, scratch, fine;
    render::RenderTarget target;
};

}

struct Simulation::Impl {
    Impl(const gpu::GpuContext& context, uint32_t width, uint32_t height, float timestep, SimulationPreset preset,
         float quality)
        : ctx(context),
          resolution(scaled(preset, quality, width, height)),
          world(ctx, previewSettings(resolution.worldN, timestep)),
          detailWorld(resolution.worldN, world.settings().cellSize, world.settings().origin),
          turbulence(ctx, detailWorld, {.rule = detail::LayerRule::OnScreen}),
          worldSampler(ctx), density(ctx), renderer(ctx), lightCache(ctx),
          views{{View(ctx, resolution.grid, width, height, preset == SimulationPreset::Comparison),
                 View(ctx, resolution.grid, width, height, preset == SimulationPreset::Comparison)}} {
        preparePlume(world);
        if (preset == SimulationPreset::Comparison) {
            uniform.emplace(ctx, previewSettings(uniformResolution(resolution), timestep));
            preparePlume(uniform->world);
        }
        turbulence.useVorticity(world.volumes().vorticity);
        views[1].camera = plumeCamera(-1.85f, 12.5f, 6.0f, 1.0f, 0.70f);
        updateViews();
    }

    float time() const { return float(world.frame()) * world.settings().dt; }
    float automaticAzimuth() const { return -0.32f + 0.27f * time(); }

    void applyObstacles() {
        if (obstacles) solids = obstacleSet(time());
        else solids.clear();
        world.setSolids(solids);
        if (uniform) uniform->world.setSolids(solids);
    }

    void updateViews(bool leftCameraOnly = false) {
        auto& left = views[0].camera;
        left = manualOrbit ? manualOrbit->camera(zoom)
                           : plumeCamera(automaticAzimuth(), leftHorizontalRadius, leftEyeHeight, zoom);
        auto active = std::span{views}.first(leftCameraOnly ? 1u : cameraCount);
        gpu::submit(ctx, "sample camera grids", [&](WGPUCommandEncoder encoder) {
            std::array<gpu::FroxelDensityJob, cameraCount> uniformJobs;
            for (size_t i = 0; i < active.size(); ++i) {
                auto& view = active[i];
                view.camera.aspect = float(view.target.width()) / float(view.target.height());
                worldSampler.encode(ctx, encoder, world.volumes(), view.camera, view.fields);
                if (uniform) {
                    const auto& fine = uniform->world.volumes();
                    uniformJobs[i] = {view.camera, resolution.grid, &fine.density, fine.cells,
                                      &view.comparison->uniformDensity};
                }
            }
            if (uniform) uniform->sampler.encode(ctx, encoder, std::span{uniformJobs}.first(active.size()));
        });
        const float dt = world.settings().dt;
        const transport::Settings step{dt, std::pow(0.97f, dt / Simulation::referenceStep), 1.0f};
        const transport::Settings reprojectOnly{0.0f, 1.0f, 0.0f};
        for (auto& view : active) {
            view.detail.synthesize(turbulence, view.camera);
            auto history = view.history;
            history.advance(view.camera, resolution.grid);
            gpu::submit(ctx, "update camera density", [&](WGPUCommandEncoder encoder) {
                if (view.comparison) {
                    // HA starts without a previous frame. Consume scratch before HB reuses it.
                    camera::CameraHistory fresh;
                    fresh.advance(view.camera, resolution.grid);
                    density.encode(ctx, encoder, fresh, step, view.fields, view.detail, view.previous,
                                   view.scratch, view.comparison->stateless);
                }
                density.encode(ctx, encoder, history, leftCameraOnly ? reprojectOnly : step,
                               view.fields, view.detail, view.previous, view.scratch, view.fine);
            });
            // A paused preview always reprojects the last physical frame, even after repeated drags.
            if (!leftCameraOnly) {
                view.history = history;
                std::swap(view.previous, view.scratch);
            }
        }
        leftCameraDirty = false;
    }

    const gpu::GpuContext& ctx;
    Resolution resolution;
    world::WorldSolver world;
    std::optional<UniformReference> uniform;
    detail::WorldField detailWorld;
    detail::GpuTurbulence turbulence;
    world::FroxelWorldSampler worldSampler;
    app::DetailDensity density;
    render::FroxelRenderer renderer;
    render::WorldLightCache lightCache;
    std::array<View, cameraCount> views;
    std::optional<LeftOrbit> manualOrbit;
    float zoom = 1.0f;
    bool leftCameraDirty = false;
    bool obstacles = false;
    std::vector<gpu::Solid> solids;
};

Simulation::Simulation(const gpu::GpuContext& ctx, uint32_t width, uint32_t height, float timestep,
                       SimulationPreset preset, float quality)
    : impl_(std::make_unique<Impl>(ctx, width, height, timestep, preset, quality)) {}
Simulation::~Simulation() = default;

void Simulation::step() {
    const auto sources = plumeSources(impl_->time());
    if (impl_->obstacles) impl_->applyObstacles();
    auto advance = [&](world::WorldSolver& solver) {
        solver.setSources(sources);
        solver.step();
    };
    advance(impl_->world);
    if (impl_->uniform) advance(impl_->uniform->world);
    impl_->updateViews();
}

void Simulation::setObstacles(bool enabled) {
    impl_->obstacles = enabled;
    impl_->applyObstacles();
}

bool Simulation::orbitLeft(float deltaAzimuth, float deltaElevation) {
    if (!std::isfinite(deltaAzimuth) || !std::isfinite(deltaElevation) ||
        (deltaAzimuth == 0.0f && deltaElevation == 0.0f)) return false;
    const double turn = 2.0 * std::numbers::pi;
    const auto current = impl_->manualOrbit.value_or(LeftOrbit{
        std::remainder(double(impl_->automaticAzimuth()), turn),
        std::atan2(double(leftEyeHeight - plumeCenter.y), double(leftHorizontalRadius))});
    const double minHeight = impl_->obstacles ? 1.8 : 0.25;
    const double minElevation = std::asin((minHeight - plumeCenter.y) / LeftOrbit::radius());
    const LeftOrbit next{std::remainder(current.azimuth + deltaAzimuth, turn),
                         std::clamp(current.elevation + deltaElevation, minElevation, std::numbers::pi * 0.45)};
    if (next.azimuth == current.azimuth && next.elevation == current.elevation) return false;
    impl_->manualOrbit = next;
    impl_->leftCameraDirty = true;
    return true;
}

bool Simulation::zoomLeft(float wheelDelta) {
    if (!std::isfinite(wheelDelta) || wheelDelta == 0.0f) return false;
    const float next = std::clamp(impl_->zoom * std::exp2(wheelDelta / 6.0f), 0.75f, 3.0f);
    if (next == impl_->zoom) return false;
    impl_->zoom = next;
    impl_->leftCameraDirty = true;
    return true;
}

float Simulation::leftZoom() const { return impl_->zoom; }

bool Simulation::resumeLeftOrbit() {
    if (!impl_->manualOrbit && impl_->zoom == 1.0f) return false;
    impl_->manualOrbit.reset();
    impl_->zoom = 1.0f;
    impl_->leftCameraDirty = true;
    return true;
}

bool Simulation::isLeftOrbitManual() const { return impl_->manualOrbit.has_value(); }

void Simulation::draw(Mode mode, const render::RenderSettings& requested) {
    render::RenderSettings settings = requested;
    if (impl_->obstacles) settings.solids = impl_->solids;
    if (!impl_->uniform && mode != Mode::HB)
        throw std::invalid_argument("High-resolution HB capture supports transported detail only");
    if (impl_->leftCameraDirty) impl_->updateViews(true);
    const auto& volumes = (mode == Mode::U ? impl_->uniform->world : impl_->world).volumes();
    const render::WorldDensity world{volumes.density, volumes.cells};
    gpu::submit(impl_->ctx, "render both cameras", [&](WGPUCommandEncoder encoder) {
        const auto illuminated = settings.singleScattering && settings.viewMode == render::ViewMode::Smoke
            ? impl_->lightCache.encode(impl_->ctx, encoder, world) : world;
        for (auto& view : impl_->views) {
            impl_->renderer.encode(impl_->ctx, encoder, view.camera, impl_->resolution.grid, view.density(mode),
                                   view.target, settings, nullptr, &illuminated);
        }
    });
}

const render::RenderTarget& Simulation::image(unsigned cameraIndex) const {
    return impl_->views.at(cameraIndex).target;
}

uint32_t Simulation::frame() const { return uint32_t(impl_->world.frame()); }
uint32_t Simulation::slices() const { return impl_->resolution.grid.nz; }

}
