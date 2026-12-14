#include "world/world_solver.hpp"

#include <ff_world_shaders.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ff::world {
namespace {

using gpu::Binding;
using gpu::BindingKind;
using gpu::FloatVolume;

// C++ mirror of SolverParams in shaders/common.wgsl.
struct SourceGpu {
    float centerRadius[4];
    float amount[4];
    float velocity[4];
};
struct alignas(16) ParamsGpu {
    float origin[3];
    float h;
    uint32_t n, sourceCount, impulseCount, macCormackScalars;
    float dt, buoyancyTemperature, buoyancyDensity, confinement;
    float densityKeep, temperatureKeep, topAbsorptionDt, pad;
    SourceGpu sources[8];
    SourceGpu impulses[8];
    uint32_t solidCount, solidPad[3];
    gpu::Solid solids[gpu::maxSolids];
};
static_assert(sizeof(SourceGpu) == 48);
static_assert(offsetof(ParamsGpu, sources) == 64);
static_assert(offsetof(ParamsGpu, solidCount) == 64 + 2 * 8 * 48);
static_assert(offsetof(ParamsGpu, solids) == 64 + 2 * 8 * 48 + 16);
static_assert(sizeof(ParamsGpu) == 64 + 2 * 8 * 48 + 16 + gpu::maxSolids * 48);

constexpr BindingKind U = BindingKind::Uniform;
constexpr BindingKind T = BindingKind::Texture3D;
constexpr BindingKind W = BindingKind::StorageTexture3D;

std::string kernel(std::string_view body) {
    std::string s(gpu::solidsWgsl);
    s += '\n';
    s.append(world_shaders::common_wgsl);
    s += '\n';
    s.append(body);
    return s;
}

gpu::Extent3D faceExtent(uint32_t n, int axis) {
    gpu::Extent3D e{n, n, n};
    (axis == 0 ? e.x : axis == 1 ? e.y : e.z) += 1;
    return e;
}

void validate(const SolverSettings& s) {
    if (s.n < 2 || s.n > 255) throw std::invalid_argument("WorldSolver: n must be in [2, 255]");
    if (!(s.cellSize > 0.0f) || !(s.dt > 0.0f)) throw std::invalid_argument("WorldSolver: cellSize and dt must be > 0");
    if (s.pressureIterations < 0) throw std::invalid_argument("WorldSolver: pressureIterations must be >= 0");
    if (!std::isfinite(s.topAbsorption) || s.topAbsorption < 0.0f)
        throw std::invalid_argument("WorldSolver: topAbsorption must be finite and nonnegative");
}

void copy(WGPUCommandEncoder enc, const FloatVolume& from, const FloatVolume& to) {
    WGPUTexelCopyTextureInfo src{};
    src.texture = from.texture();
    WGPUTexelCopyTextureInfo dst{};
    dst.texture = to.texture();
    const gpu::Extent3D e = from.size();
    const WGPUExtent3D extent{e.x, e.y, e.z};
    wgpuCommandEncoderCopyTextureToTexture(enc, &src, &dst, &extent);
}

}  // namespace

struct WorldSolver::Impl {
    const gpu::GpuContext& ctx;
    SolverSettings settings;
    std::vector<SmokeSource> sources;
    std::vector<Impulse> impulses;
    std::vector<gpu::Solid> solids;
    uint64_t frame = 0;

    gpu::GpuBuffer params;
    FloatVolume density[2], temperature[2], u[2], v[2], w[2], pressure[2], divergence, omega[3], omegaLength;
    int scalar = 0, vel = 0, pres = 0;  // index of the current texture of each ping-pong pair
    WorldVolumes out;

    gpu::ComputeProgram sourcesK, vorticityK, forcesK, advectVelocityK, divergenceK, jacobiK, projectK, advectScalarsK;

    struct ScalarCorrection {
        FloatVolume density, temperature;
        gpu::ComputeProgram correct;
        ScalarCorrection(const gpu::GpuContext& c, uint32_t n)
            : density(c, {n, n, n}, "predicted density"), temperature(c, {n, n, n}, "predicted temperature"),
              correct(c, "world_correct_scalars", kernel(world_shaders::correct_scalars_wgsl),
                      {U, T, T, T, T, T, T, T, W, W}) {}
    };
    std::unique_ptr<ScalarCorrection> correction;

    void configureCorrection(bool enabled) {
        if (enabled && !correction) correction = std::make_unique<ScalarCorrection>(ctx, settings.n);
        if (!enabled) correction.reset();
    }

    static FloatVolume cells(const gpu::GpuContext& c, uint32_t n, const char* label) {
        return FloatVolume(c, {n, n, n}, label);
    }
    static FloatVolume faces(const gpu::GpuContext& c, uint32_t n, int axis, const char* label) {
        return FloatVolume(c, faceExtent(n, axis), label);
    }

    Impl(const gpu::GpuContext& c, const SolverSettings& s)
        : ctx(c), settings((validate(s), s)),
          params(c, sizeof(ParamsGpu), WGPUBufferUsage_Uniform, "world solver params"),
          density{cells(c, s.n, "world density A"), cells(c, s.n, "world density B")},
          temperature{cells(c, s.n, "world temperature A"), cells(c, s.n, "world temperature B")},
          u{faces(c, s.n, 0, "world u A"), faces(c, s.n, 0, "world u B")},
          v{faces(c, s.n, 1, "world v A"), faces(c, s.n, 1, "world v B")},
          w{faces(c, s.n, 2, "world w A"), faces(c, s.n, 2, "world w B")},
          pressure{cells(c, s.n, "world pressure A"), cells(c, s.n, "world pressure B")},
          divergence(cells(c, s.n, "world divergence")),
          omega{cells(c, s.n, "world omega x"), cells(c, s.n, "world omega y"), cells(c, s.n, "world omega z")},
          omegaLength(cells(c, s.n, "world omega length")),
          out{cells(c, s.n, "world density"),
              {faces(c, s.n, 0, "world velocity x"), faces(c, s.n, 1, "world velocity y"),
               faces(c, s.n, 2, "world velocity z")},
              cells(c, s.n, "world vorticity"),
              {s.origin, s.cellSize},
              {}},
          sourcesK(c, "world_sources", kernel(world_shaders::sources_wgsl), {U, T, T, W, W}),
          vorticityK(c, "world_vorticity", kernel(world_shaders::vorticity_wgsl), {U, T, T, T, W, W, W, W}),
          forcesK(c, "world_forces", kernel(world_shaders::forces_wgsl), {U, T, T, T, T, T, T, T, T, T, W, W, W}),
          advectVelocityK(c, "world_advect_velocity", kernel(world_shaders::advect_velocity_wgsl), {U, T, T, T, W, W, W}),
          divergenceK(c, "world_divergence", kernel(world_shaders::divergence_wgsl), {U, T, T, T, W}),
          jacobiK(c, "world_jacobi", kernel(world_shaders::jacobi_wgsl), {U, T, T, W}),
          projectK(c, "world_project", kernel(world_shaders::project_wgsl), {U, T, T, T, T, W, W, W}),
          advectScalarsK(c, "world_advect_scalars", kernel(world_shaders::advect_scalars_wgsl), {U, T, T, T, T, T, W, W}) {
        for (int a = 0; a < 3; ++a) out.velocityGeometry[size_t(a)] = macFaceGeometry(out.cells, a);
        out.cells.validate({s.n, s.n, s.n});
        configureCorrection(s.macCormackScalars);
    }

    void writeParams() {
        const SolverSettings& s = settings;
        ParamsGpu p{};
        p.origin[0] = s.origin.x, p.origin[1] = s.origin.y, p.origin[2] = s.origin.z;
        p.h = s.cellSize;
        p.n = s.n;
        p.sourceCount = uint32_t(sources.size());
        p.impulseCount = uint32_t(impulses.size());
        p.macCormackScalars = s.macCormackScalars;
        p.dt = s.dt;
        p.buoyancyTemperature = s.buoyancyTemperature;
        p.buoyancyDensity = s.buoyancyDensity;
        p.confinement = s.vorticityConfinement;
        p.densityKeep = std::max(0.0f, 1.0f - s.densityDissipation * s.dt);
        p.temperatureKeep = std::max(0.0f, 1.0f - s.temperatureDissipation * s.dt);
        p.topAbsorptionDt = s.topAbsorption * s.dt;
        for (size_t i = 0; i < sources.size(); ++i) {
            const SmokeSource& q = sources[i];
            SourceGpu& g = p.sources[i];
            g.centerRadius[0] = q.center.x, g.centerRadius[1] = q.center.y, g.centerRadius[2] = q.center.z;
            g.centerRadius[3] = q.radius;
            g.amount[0] = q.density, g.amount[1] = q.temperature;
            g.velocity[0] = q.velocity.x, g.velocity[1] = q.velocity.y, g.velocity[2] = q.velocity.z;
            g.velocity[3] = q.setsVelocity ? 1.0f : 0.0f;
        }
        for (size_t i = 0; i < impulses.size(); ++i) {
            const Impulse& q = impulses[i];
            SourceGpu& g = p.impulses[i];
            g.centerRadius[0] = q.center.x, g.centerRadius[1] = q.center.y, g.centerRadius[2] = q.center.z;
            g.centerRadius[3] = q.radius;
            g.velocity[0] = q.velocity.x, g.velocity[1] = q.velocity.y, g.velocity[2] = q.velocity.z;
        }
        p.solidCount = uint32_t(solids.size());
        for (size_t i = 0; i < solids.size(); ++i) p.solids[i] = solids[i];
        params.write(ctx, &p, sizeof(p));
    }

    gpu::Extent3D cellGroups() const { return gpu::workgroups({settings.n, settings.n, settings.n}); }
    gpu::Extent3D faceGroups() const {
        const uint32_t m = settings.n + 1;
        return gpu::workgroups({m, m, m});
    }
    Binding P() const { return Binding::of(params); }
    static Binding t(const FloatVolume& f) { return Binding::of(f.view()); }

    void encodeVorticity(WGPUCommandEncoder enc, gpu::GpuTimer* timer) {
        const Binding b[] = {P(), t(u[vel]), t(v[vel]), t(w[vel]), t(omega[0]), t(omega[1]), t(omega[2]), t(omegaLength)};
        vorticityK.encode(ctx, enc, b, cellGroups(), timer);
    }

    void encodeDivergence(WGPUCommandEncoder enc, gpu::GpuTimer* timer) {
        const Binding b[] = {P(), t(u[vel]), t(v[vel]), t(w[vel]), t(divergence)};
        divergenceK.encode(ctx, enc, b, cellGroups(), timer);
    }

    void encodeOutputs(WGPUCommandEncoder enc) {
        copy(enc, density[scalar], out.density);
        copy(enc, u[vel], out.velocity[0]);
        copy(enc, v[vel], out.velocity[1]);
        copy(enc, w[vel], out.velocity[2]);
        copy(enc, omegaLength, out.vorticity);
    }

    void step(gpu::GpuTimer* timer) {
        writeParams();
        gpu::submit(ctx, "world step", [&](WGPUCommandEncoder enc) {
            const int s0 = scalar, s1 = 1 - scalar;
            {
                const Binding b[] = {P(), t(density[s0]), t(temperature[s0]), t(density[s1]), t(temperature[s1])};
                sourcesK.encode(ctx, enc, b, cellGroups(), timer);
                scalar = s1;
            }
            {
                const int a = vel, z = 1 - vel;
                const Binding b[] = {P(),           t(u[a]),        t(v[a]),        t(w[a]),
                                     t(density[scalar]), t(temperature[scalar]), t(omega[0]), t(omega[1]),
                                     t(omega[2]),   t(omegaLength), t(u[z]),        t(v[z]),
                                     t(w[z])};
                forcesK.encode(ctx, enc, b, faceGroups(), timer);
                vel = z;
            }
            {
                const int a = vel, z = 1 - vel;
                const Binding b[] = {P(), t(u[a]), t(v[a]), t(w[a]), t(u[z]), t(v[z]), t(w[z])};
                advectVelocityK.encode(ctx, enc, b, faceGroups(), timer);
                vel = z;
            }
            encodeDivergence(enc, timer);
            for (int i = 0; i < settings.pressureIterations; ++i) {
                const Binding b[] = {P(), t(pressure[pres]), t(divergence), t(pressure[1 - pres])};
                jacobiK.encode(ctx, enc, b, cellGroups(), timer);
                pres = 1 - pres;
            }
            {
                const int a = vel, z = 1 - vel;
                const Binding b[] = {P(), t(u[a]), t(v[a]), t(w[a]), t(pressure[pres]), t(u[z]), t(v[z]), t(w[z])};
                projectK.encode(ctx, enc, b, faceGroups(), timer);
                vel = z;
            }
            {
                const int a = scalar, z = 1 - scalar;
                const Binding b[] = {P(), t(u[vel]), t(v[vel]), t(w[vel]), t(density[a]), t(temperature[a]),
                                     t(correction ? correction->density : density[z]),
                                     t(correction ? correction->temperature : temperature[z])};
                advectScalarsK.encode(ctx, enc, b, cellGroups(), timer);
                if (correction) {
                    const Binding fix[] = {P(), t(u[vel]), t(v[vel]), t(w[vel]), t(density[a]), t(temperature[a]),
                                           t(correction->density), t(correction->temperature), t(density[z]), t(temperature[z])};
                    correction->correct.encode(ctx, enc, fix, cellGroups(), timer);
                }
                scalar = z;
            }
            encodeVorticity(enc, timer);
            encodeOutputs(enc);
        });
        impulses.clear();
        ++frame;
    }

    void refreshOutputs() {
        writeParams();
        gpu::submit(ctx, "world refresh", [&](WGPUCommandEncoder enc) {
            encodeVorticity(enc, nullptr);
            encodeOutputs(enc);
        });
    }
};

WorldSolver::WorldSolver(const gpu::GpuContext& ctx, const SolverSettings& settings)
    : impl_(std::make_unique<Impl>(ctx, settings)) {}
WorldSolver::~WorldSolver() = default;

const SolverSettings& WorldSolver::settings() const { return impl_->settings; }

void WorldSolver::setSettings(const SolverSettings& s) {
    const SolverSettings& o = impl_->settings;
    if (s.n != o.n || s.cellSize != o.cellSize || s.origin != o.origin)
        throw std::invalid_argument("WorldSolver::setSettings: n, cellSize and origin cannot change");
    validate(s);
    impl_->configureCorrection(s.macCormackScalars);
    impl_->settings = s;
}

void WorldSolver::setSources(std::span<const SmokeSource> sources) {
    if (sources.size() > size_t(maxSources)) throw std::invalid_argument("WorldSolver: at most 8 sources");
    for (const SmokeSource& q : sources)
        if (!(q.radius > 0.0f)) throw std::invalid_argument("WorldSolver: source radius must be > 0");
    impl_->sources.assign(sources.begin(), sources.end());
}

void WorldSolver::setSolids(std::span<const gpu::Solid> solids) {
    if (solids.size() > gpu::maxSolids) throw std::invalid_argument("WorldSolver: at most 8 solids");
    for (const gpu::Solid& s : solids) {
        const bool sphere = s.kind < 0.5f || s.kind > 2.5f;
        const float smallest = sphere ? s.halfExtent.x : std::min({s.halfExtent.x, s.halfExtent.y, s.halfExtent.z});
        if (!(smallest > 0.0f) || !(s.rounding >= 0.0f) || (!sphere && s.rounding > smallest))
            throw std::invalid_argument("WorldSolver: solid sizes must be positive and the rounding at most the smallest half extent");
    }
    impl_->solids.assign(solids.begin(), solids.end());
}

void WorldSolver::addImpulse(const Impulse& impulse) {
    if (impl_->impulses.size() >= size_t(maxImpulses)) throw std::invalid_argument("WorldSolver: at most 8 impulses per step");
    if (!(impulse.radius > 0.0f)) throw std::invalid_argument("WorldSolver: impulse radius must be > 0");
    impl_->impulses.push_back(impulse);
}

void WorldSolver::step(gpu::GpuTimer* timer) { impl_->step(timer); }
uint64_t WorldSolver::frame() const { return impl_->frame; }
const WorldVolumes& WorldSolver::volumes() const { return impl_->out; }

void WorldSolver::reset() {
    Impl& m = *impl_;
    const uint32_t n = m.settings.n;
    const std::vector<float> zeroCells(size_t(n) * n * n, 0.0f);
    for (int i = 0; i < 2; ++i) {
        m.density[i].upload(m.ctx, zeroCells);
        m.temperature[i].upload(m.ctx, zeroCells);
        m.pressure[i].upload(m.ctx, zeroCells);
        m.u[i].upload(m.ctx, std::vector<float>(m.u[i].size().cells(), 0.0f));
        m.v[i].upload(m.ctx, std::vector<float>(m.v[i].size().cells(), 0.0f));
        m.w[i].upload(m.ctx, std::vector<float>(m.w[i].size().cells(), 0.0f));
    }
    m.impulses.clear();
    m.frame = 0;
    m.refreshOutputs();
}

void WorldSolver::setScalars(std::span<const float> density, std::span<const float> temperature) {
    Impl& m = *impl_;
    m.density[m.scalar].upload(m.ctx, density);
    m.temperature[m.scalar].upload(m.ctx, temperature);
    m.refreshOutputs();
}

void WorldSolver::setVelocity(std::span<const float> u, std::span<const float> v, std::span<const float> w) {
    Impl& m = *impl_;
    m.u[m.vel].upload(m.ctx, u);
    m.v[m.vel].upload(m.ctx, v);
    m.w[m.vel].upload(m.ctx, w);
    m.refreshOutputs();
}

std::vector<float> WorldSolver::readTemperature() const { return impl_->temperature[impl_->scalar].readBack(impl_->ctx); }

std::vector<float> WorldSolver::readDivergence() const {
    Impl& m = *impl_;
    m.writeParams();
    gpu::submit(m.ctx, "world divergence", [&](WGPUCommandEncoder enc) { m.encodeDivergence(enc, nullptr); });
    return m.divergence.readBack(m.ctx);
}

}  // namespace ff::world
