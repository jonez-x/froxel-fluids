// GPU tests for the world solver: rest stays at rest, hot smoke rises, projection reduces the
// divergence, vorticity of a solid-body rotation, impulses, determinism, output layout.
// Skipped (not failed) without a GPU.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "world/world_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

using namespace ff;
using world::SolverSettings;
using world::WorldSolver;

namespace {

gpu::GpuContext* context() {
    static std::optional<gpu::GpuContext> ctx;
    static bool tried = false;
    if (!tried) {
        tried = true;
        try {
            ctx = gpu::GpuContext::create();
        } catch (const gpu::NoAdapterError& e) {
            MESSAGE("skipped: ", e.what());
        }
    }
    return ctx ? &*ctx : nullptr;
}

SolverSettings small() {
    SolverSettings s;
    s.n = 32;
    s.cellSize = 0.25f;
    s.origin = {-4.0f, 0.0f, -4.0f};
    return s;
}

world::SmokeSource bottomSource() {
    world::SmokeSource q;
    q.center = {0.0f, 1.0f, 0.0f};
    q.radius = 0.8f;
    q.density = 4.0f;
    q.temperature = 6.0f;
    return q;
}

double meanAbs(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += std::abs(double(x));
    return v.empty() ? 0.0 : s / double(v.size());
}

}  // namespace

TEST_CASE("output layout: MAC faces and geometry") {
    gpu::GpuContext* ctx = context();
    if (!ctx) return;
    const WorldSolver solver(*ctx, small());
    const world::WorldVolumes& v = solver.volumes();
    CHECK(v.density.size().x == 32);
    CHECK(v.velocity[0].size().x == 33);
    CHECK(v.velocity[1].size().y == 33);
    CHECK(v.velocity[2].size().z == 33);
    CHECK(v.velocityGeometry[0].origin.x == doctest::Approx(-4.125f));
    CHECK(v.velocityGeometry[0].origin.y == doctest::Approx(0.0f));
    CHECK(v.cells.cellSize == 0.25f);
}

TEST_CASE("without sources the fluid stays exactly at rest") {
    gpu::GpuContext* ctx = context();
    if (!ctx) return;
    WorldSolver solver(*ctx, small());
    for (int i = 0; i < 10; ++i) solver.step();
    const world::WorldVolumes& v = solver.volumes();
    for (const auto& c : v.velocity) {
        const std::vector<float> data = c.readBack(*ctx);
        CHECK(*std::max_element(data.begin(), data.end()) == 0.0f);
        CHECK(*std::min_element(data.begin(), data.end()) == 0.0f);
    }
    CHECK(meanAbs(v.density.readBack(*ctx)) == 0.0);
}

TEST_CASE("hot smoke rises and stays inside the box") {
    gpu::GpuContext* ctx = context();
    if (!ctx) return;
    WorldSolver solver(*ctx, small());
    const world::SmokeSource src = bottomSource();
    solver.setSources({&src, 1});
    for (int i = 0; i < 120; ++i) solver.step();
    const std::vector<float> d = solver.volumes().density.readBack(*ctx);
    const std::vector<float> vy = solver.volumes().velocity[1].readBack(*ctx);
    double mass = 0.0, my = 0.0;
    const uint32_t n = 32;
    for (uint32_t k = 0; k < n; ++k)
        for (uint32_t j = 0; j < n; ++j)
            for (uint32_t i = 0; i < n; ++i) {
                const double rho = d[i + n * (j + n * k)];
                mass += rho;
                my += rho * (0.25 * (j + 0.5));
            }
    const double centroidY = my / mass;
    MESSAGE("mass ", mass, ", centroid height ", centroidY, " m (source at 1 m), max v_y ",
            *std::max_element(vy.begin(), vy.end()));
    CHECK(mass > 0.0);
    CHECK(centroidY > 1.5);
    CHECK(*std::max_element(vy.begin(), vy.end()) > 0.5f);
    for (float x : d) REQUIRE(std::isfinite(x));
}

TEST_CASE("more Jacobi iterations leave less divergence") {
    gpu::GpuContext* ctx = context();
    if (!ctx) return;
    double residual[2];
    const int iterations[2] = {5, 150};
    for (int r = 0; r < 2; ++r) {
        SolverSettings s = small();
        s.pressureIterations = iterations[r];
        WorldSolver solver(*ctx, s);
        const world::SmokeSource src = bottomSource();
        solver.setSources({&src, 1});
        for (int i = 0; i < 30; ++i) solver.step();
        const double div = meanAbs(solver.readDivergence());
        double speed = 0.0;
        for (const auto& c : solver.volumes().velocity) speed += meanAbs(c.readBack(*ctx)) / 3.0;
        residual[r] = div * s.cellSize / speed;  // divergence relative to the velocity scale
        MESSAGE(iterations[r], " iterations: mean |div| h / mean |u| = ", residual[r]);
    }
    CHECK(residual[1] < 0.5 * residual[0]);
    CHECK(residual[1] < 0.05);
}

TEST_CASE("upper tracer absorption follows height and applies once in either advection scheme") {
    auto* ctx = context();
    if (!ctx) return;
    auto s = small();
    s.n = 16;
    s.dt = 0.1f;
    s.pressureIterations = 0;
    s.buoyancyTemperature = s.buoyancyDensity = s.vorticityConfinement = 0.0f;
    s.densityDissipation = 1.0f;
    s.temperatureDissipation = 2.0f;
    s.topAbsorption = 7.0f;
    const size_t count = size_t(s.n) * s.n * s.n;
    for (bool corrected : {false, true}) {
        s.macCormackScalars = corrected;
        WorldSolver solver(*ctx, s);
        solver.setScalars(std::vector<float>(count, 1.0f), std::vector<float>(count, -1.0f));
        solver.step();
        const auto density = solver.volumes().density.readBack(*ctx);
        const auto temperature = solver.readTemperature();
        for (uint32_t j = 0; j < s.n; ++j) {
            const float h = (float(j) + 0.5f) / float(s.n);
            const float a = std::clamp(3.0f * h - 2.0f, 0.0f, 1.0f);
            const float weight = a * a * (3.0f - 2.0f * a);
            const float keep = std::exp(-s.topAbsorption * s.dt * weight);
            const size_t cell = size_t(s.n) * j;
            CAPTURE(corrected);
            CAPTURE(j);
            CHECK(density[cell] == doctest::Approx(0.9f * keep).epsilon(2e-6));
            CHECK(temperature[cell] == doctest::Approx(-0.8f * keep).epsilon(2e-6));
        }
    }
}

TEST_CASE("vorticity of a solid-body rotation is 2 Omega") {
    gpu::GpuContext* ctx = context();
    if (!ctx) return;
    const SolverSettings s = small();
    WorldSolver solver(*ctx, s);
    const uint32_t n = s.n;
    const float h = s.cellSize, omega = 1.5f;
    // u = Omega x r around the vertical axis through the box center: u_x = -Omega z, u_z = Omega x
    std::vector<float> u(size_t(n + 1) * n * n), v(size_t(n) * (n + 1) * n, 0.0f), w(size_t(n) * n * (n + 1));
    for (uint32_t k = 0; k < n; ++k)
        for (uint32_t j = 0; j < n; ++j)
            for (uint32_t i = 0; i <= n; ++i) u[i + (n + 1) * (j + n * k)] = -omega * (s.origin.z + h * (k + 0.5f));
    for (uint32_t k = 0; k <= n; ++k)
        for (uint32_t j = 0; j < n; ++j)
            for (uint32_t i = 0; i < n; ++i) w[i + n * (j + n * k)] = omega * (s.origin.x + h * (i + 0.5f));
    solver.setVelocity(u, v, w);
    const std::vector<float> vort = solver.volumes().vorticity.readBack(*ctx);
    float maxErr = 0.0f;
    for (uint32_t k = 2; k + 2 < n; ++k)
        for (uint32_t j = 2; j + 2 < n; ++j)
            for (uint32_t i = 2; i + 2 < n; ++i) maxErr = std::max(maxErr, std::abs(vort[i + n * (j + n * k)] - 2.0f * omega));
    MESSAGE("interior max | |omega| - 2 Omega | = ", maxErr);
    CHECK(maxErr < 1e-3f);
}

TEST_CASE("an impulse kicks the fluid locally, once") {
    gpu::GpuContext* ctx = context();
    if (!ctx) return;
    WorldSolver solver(*ctx, small());
    solver.addImpulse({{0.0f, 4.0f, 0.0f}, 1.0f, {3.0f, 0.0f, 0.0f}});
    solver.step();
    const std::vector<float> ux = solver.volumes().velocity[0].readBack(*ctx);
    const float peak = *std::max_element(ux.begin(), ux.end());
    // far corner stays almost still
    const uint32_t n = 32;
    const float corner = std::abs(ux[1 + (n + 1) * (1 + n * 1)]);
    MESSAGE("peak u_x ", peak, ", corner ", corner);
    CHECK(peak > 1.0f);
    CHECK(corner < 0.05f * peak);
    solver.step();  // no second kick: the peak decays (projection, advection), never grows
    const std::vector<float> ux2 = solver.volumes().velocity[0].readBack(*ctx);
    CHECK(*std::max_element(ux2.begin(), ux2.end()) <= peak + 1e-4f);
}

TEST_CASE("the solver is deterministic") {
    gpu::GpuContext* ctx = context();
    if (!ctx) return;
    std::vector<float> runs[2];
    for (auto& r : runs) {
        WorldSolver solver(*ctx, small());
        const world::SmokeSource src = bottomSource();
        solver.setSources({&src, 1});
        for (int i = 0; i < 20; ++i) solver.step();
        r = solver.volumes().density.readBack(*ctx);
    }
    CHECK(std::memcmp(runs[0].data(), runs[1].data(), runs[0].size() * sizeof(float)) == 0);
}

TEST_CASE("bounded MacCormack transport retains a translating scalar peak") {
    auto* ctx = context();
    if (!ctx) return;
    SolverSettings s = small();
    s.dt = 0.125f; // constant 1 m/s translates by half a cell each step
    s.pressureIterations = 0;
    s.buoyancyTemperature = s.buoyancyDensity = s.vorticityConfinement = 0.0f;
    s.densityDissipation = s.temperatureDissipation = 0.0f;
    const uint32_t n = s.n;
    const size_t cells = size_t(n) * n * n;
    const auto profile = [](float x) { return std::exp(-0.5f * x * x / (1.4f * 1.4f)); };
    std::vector<float> density(cells), temperature(cells);
    for (size_t k = 0; k < cells; ++k) {
        density[k] = profile(float(k % n) - 12.0f);
        temperature[k] = 3.0f * density[k] - 2.0f;
    }
    const std::vector<float> uniform(size_t(n + 1) * n * n, 1.0f), zero(uniform.size(), 0.0f);
    double errors[2]{};
    float peaks[2]{};
    for (int corrected = 0; corrected < 2; ++corrected) {
        s.macCormackScalars = corrected != 0;
        WorldSolver solver(*ctx, s);
        solver.setScalars(density, temperature);
        solver.setVelocity(uniform, zero, zero);
        for (int i = 0; i < 8; ++i) solver.step();
        const auto d = solver.volumes().density.readBack(*ctx), t = solver.readTemperature();
        const auto range = std::minmax_element(d.begin(), d.end());
        CHECK(*range.first >= 0.0f);
        CHECK(*range.second <= 1.0f + 1e-6f);
        const auto tRange = std::minmax_element(t.begin(), t.end());
        CHECK(*tRange.first >= -2.0f - 1e-6f);
        CHECK(*tRange.second <= 1.0f + 1e-6f);
        peaks[corrected] = *range.second;
        for (uint32_t i = 6; i < n - 4; ++i) {
            const size_t k = i + n * (n / 2 + n * (n / 2));
            errors[corrected] += std::abs(d[k] - profile(float(i) - 16.0f));
            CHECK(t[k] == doctest::Approx(3.0f * d[k] - 2.0f).epsilon(2e-5));
        }
    }
    MESSAGE("translating plume: summed absolute error ", errors[0], " -> ", errors[1],
            "; peak ", peaks[0], " -> ", peaks[1]);
    CHECK(errors[1] < 0.75 * errors[0]);
    CHECK(peaks[1] > peaks[0] + 0.05f);
    CHECK(ctx->errors().empty());
}

TEST_CASE("toggling scalar correction preserves uniform tracers and applies decay exactly once") {
    auto* ctx = context();
    if (!ctx) return;
    SolverSettings s = small();
    s.n = 8;
    s.pressureIterations = 0;
    s.dt = 0.1f;
    s.densityDissipation = 2.0f;
    s.temperatureDissipation = 3.0f;
    s.buoyancyTemperature = s.buoyancyDensity = s.vorticityConfinement = 0.0f;
    WorldSolver solver(*ctx, s);
    const size_t cells = size_t(s.n) * s.n * s.n;
    solver.setScalars(std::vector<float>(cells, 1.0f), std::vector<float>(cells, -1.0f));
    const std::vector<float> moving(size_t(s.n + 1) * s.n * s.n, -3.0f), zero(moving.size(), 0.0f);
    solver.setVelocity(moving, zero, zero);
    float d = 1.0f, t = -1.0f;
    for (bool enabled : {true, false, true}) {
        s.macCormackScalars = enabled;
        solver.setSettings(s);
        solver.step();
        d *= 0.8f;
        t *= 0.7f;
        const auto smoke = solver.volumes().density.readBack(*ctx), heat = solver.readTemperature();
        for (size_t i = 0; i < cells; ++i) {
            REQUIRE(smoke[i] == doctest::Approx(d).epsilon(2e-6));
            REQUIRE(heat[i] == doctest::Approx(t).epsilon(2e-6));
        }
    }
}
