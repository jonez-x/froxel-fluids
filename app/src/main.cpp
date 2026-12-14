// froxel_app: the integrated pipeline, one fixed time step per frame, two scripted cameras.
//
//   1. World step      GPU Stable Fluids on a MAC grid (world_solver, ff_world_solver), once per frame
//   per camera:
//   2. Sampling        world density and velocity at the froxel centers (FroxelWorldSampler)
//   3. Turbulence      procedural detail velocity per froxel, driven by the solver's |curl u|
//                      (turbulence_synthesis, ff_detail_gpu)
//   4. Transport       detail layer D carried from the previous frustum along world + detail velocity
//                      (detail_transport, ff_transport_gpu)
//   5. Compose         fine density = max(world density + D, 0)
//   6. Ray march       froxel renderer (froxel_render, ff_render)
//
// Every camera is rendered twice: "world" (step 2 density only) and "hybrid" (step 5), so the effect
// of the detail layer is visible side by side.
//
// Output in --out DIR: cam<A|B>_<world|hybrid>_f<frame>.png every --png-every frames and
// froxel_app_summary.txt (GPU time per stage, detail statistics).
#include "scene.hpp"

#include "camera/history.hpp"
#include "detail/gpu_turbulence.hpp"
#include "gpu/compute.hpp"
#include "gpu/context.hpp"
#include "gpu/float_volume.hpp"
#include "gpu/timer.hpp"
#include "render/froxel_renderer.hpp"
#include "transport/transport_gpu.hpp"
#include "util/png.hpp"
#include "world/froxel_world.hpp"
#include "world/world_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ff;

namespace {

constexpr std::string_view kComposeWgsl = R"WGSL(
@group(0) @binding(0) var worldDensity: texture_3d<f32>;
@group(0) @binding(1) var detail: texture_3d<f32>;
@group(0) @binding(2) var fineDensity: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= textureDimensions(fineDensity))) {
        return;
    }
    let cell = vec3<i32>(id);
    let value = textureLoad(worldDensity, cell, 0).x + textureLoad(detail, cell, 0).x;
    textureStore(fineDensity, cell, vec4<f32>(max(value, 0.0), 0.0, 0.0, 0.0));
}
)WGSL";

struct Options {
    std::string out = "froxel_app_out";
    int frames = 240;
    int pngEvery = 60;
    uint32_t worldN = 64;
    int width = 480, height = 270;
    camera::FroxelGrid froxels;  // default 160 x 90 x 64
    transport::Settings transport{1.0f / 60.0f, 0.97f, 1.0f};
    double detailStrength = 1.0;
    bool impulse = true;
};

void usage() {
    std::fprintf(stderr,
                 "usage: froxel_app [--out DIR] [--frames N] [--png-every K] [--world-n N] [--width W] [--height H]\n"
                 "                  [--froxels NXxNYxNZ] [--decay D] [--source-scale S] [--detail-strength A]\n"
                 "                  [--no-impulse]\n");
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view k = argv[i];
        if (k == "--help" || k == "-h") return false;
        if (k == "--no-impulse") {
            o.impulse = false;
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argv[i]);
            return false;
        }
        const char* v = argv[++i];
        if (k == "--out") o.out = v;
        else if (k == "--frames") o.frames = std::atoi(v);
        else if (k == "--png-every") o.pngEvery = std::atoi(v);
        else if (k == "--world-n") o.worldN = uint32_t(std::atoi(v));
        else if (k == "--width") o.width = std::atoi(v);
        else if (k == "--height") o.height = std::atoi(v);
        else if (k == "--decay") o.transport.decay = float(std::atof(v));
        else if (k == "--source-scale") o.transport.sourceScale = float(std::atof(v));
        else if (k == "--detail-strength") o.detailStrength = std::atof(v);
        else if (k == "--froxels") {
            unsigned x = 0, y = 0, z = 0;
            if (std::sscanf(v, "%ux%ux%u", &x, &y, &z) != 3 || x < 1 || y < 1 || z < 1 || x > 256 || y > 256 || z > 256) {
                std::fprintf(stderr, "bad --froxels %s (NXxNYxNZ, each 1..256)\n", v);
                return false;
            }
            o.froxels = {x, y, z};
        } else {
            std::fprintf(stderr, "unknown option %s\n", argv[i - 1]);
            return false;
        }
    }
    if (o.frames < 1 || o.worldN < 8 || o.worldN > 255 || o.width < 8 || o.height < 8) {
        std::fprintf(stderr, "invalid arguments\n");
        return false;
    }
    return true;
}

// Everything that belongs to one camera.
struct CameraState {
    camera::Camera (*path)(float);
    std::string name;
    camera::CameraHistory history;
    world::FroxelWorldFields fields;
    detail::FroxelDetail detail;
    gpu::FloatVolume detailPrevious, detailCurrent;  // transport ping-pong
    gpu::FloatVolume fine;                          // composed density
    render::RenderTarget worldImage, hybridImage;

    CameraState(const gpu::GpuContext& ctx, const camera::FroxelGrid& g, camera::Camera (*p)(float), std::string n,
                uint32_t w, uint32_t h)
        : path(p), name(std::move(n)), fields(ctx, g), detail(ctx, g),
          detailPrevious(ctx, {g.nx, g.ny, g.nz}, "detail previous"),
          detailCurrent(ctx, {g.nx, g.ny, g.nz}, "detail current"), fine(ctx, {g.nx, g.ny, g.nz}, "fine density"),
          worldImage(ctx, w, h), hybridImage(ctx, w, h) {}
};

std::string stageOf(const std::string& pass) {
    if (pass.rfind("world_", 0) == 0) return "world";
    if (pass == "froxel_density_batch") return "sampling";
    if (pass == "turbulence") return "turbulence";
    if (pass == "detail_transport") return "transport";
    if (pass == "compose") return "compose";
    if (pass == "froxel_render") return "render";
    return "other";
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) {
        usage();
        return 1;
    }

    std::optional<gpu::GpuContext> ctx;
    try {
        ctx = gpu::GpuContext::create();
    } catch (const gpu::NoAdapterError& e) {
        std::fprintf(stderr, "no suitable GPU adapter found: %s\n", e.what());
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();

    // 1. world
    world::WorldSolver solver(*ctx, app::worldSettings(o.worldN));
    const world::SolverSettings ws = solver.settings();
    const world::SmokeSource source = app::plumeSource();
    solver.setSources({&source, 1});
    o.transport.dt = ws.dt;

    // 3. turbulence synthesis on the solver's grid; |curl u| comes from the solver's vorticity texture,
    // the WorldField only gives the grid geometry.
    const detail::WorldField worldGeometry(ws.n, double(ws.cellSize), glm::dvec3(ws.origin));
    detail::DetailSettings detailSettings;
    detailSettings.rule = detail::LayerRule::OnScreen;
    detailSettings.strength = o.detailStrength;
    detail::GpuTurbulence turbulence(*ctx, worldGeometry, detailSettings);
    turbulence.useVorticity(solver.volumes().vorticity);

    world::FroxelWorldSampler sampler(*ctx);
    transport::GpuTransport transport(*ctx);
    render::FroxelRenderer renderer(*ctx);
    const gpu::ComputeProgram compose(*ctx, "compose", kComposeWgsl,
                                      {gpu::BindingKind::Texture3D, gpu::BindingKind::Texture3D,
                                       gpu::BindingKind::StorageTexture3D});

    const camera::FroxelGrid grid = o.froxels;
    std::vector<std::unique_ptr<CameraState>> cams;
    cams.push_back(std::make_unique<CameraState>(*ctx, grid, app::cameraA, "A", uint32_t(o.width), uint32_t(o.height)));
    cams.push_back(std::make_unique<CameraState>(*ctx, grid, app::cameraB, "B", uint32_t(o.width), uint32_t(o.height)));

    std::filesystem::create_directories(o.out);
    const std::string base = o.out + "/";

    std::map<std::string, double> msTotal;
    int timedFrames = 0, pngs = 0;
    double lastMaxDetail = 0.0, lastMeanAbsDetail = 0.0;

    for (int f = 0; f < o.frames; ++f) {
        const float t = float(f) * ws.dt;
        if (o.impulse && f == o.frames / 2) solver.addImpulse({{0.0f, 3.0f, 0.0f}, 1.5f, {4.0f, 0.0f, 0.0f}});

        gpu::GpuTimer timer(*ctx, 512);
        solver.step(&timer);

        for (auto& cs : cams) {
            const camera::Camera cam = cs->path(t);
            cs->history.advance(cam, grid);

            // 2. world fields at the froxel centers, 3. detail velocity
            sampler.dispatch(*ctx, solver.volumes(), cam, cs->fields, &timer);
            cs->detail.synthesize(turbulence, cam, &timer);

            gpu::submit(*ctx, "camera " + cs->name, [&](WGPUCommandEncoder enc) {
                // 4. transport of the detail layer from the previous frustum
                transport::GpuFroxelFields fields;
                for (int a = 0; a < 3; ++a) fields.velocity[a] = &cs->fields.velocity[a];
                fields.worldDensity = &cs->fields.density;
                fields.detailVelocity = &cs->detail.buffer();
                transport.encode(*ctx, enc, cs->history, o.transport, fields, cs->detailPrevious, cs->detailCurrent,
                                 &timer);

                // 5. compose
                const gpu::Binding bindings[] = {gpu::Binding::of(cs->fields.density.view()),
                                                 gpu::Binding::of(cs->detailCurrent.view()),
                                                 gpu::Binding::of(cs->fine.view())};
                compose.encode(*ctx, enc, bindings, gpu::workgroups(cs->fine.size()), &timer);

                // 6. ray march: world only and hybrid
                renderer.encode(*ctx, enc, cam, grid, cs->fields.density, cs->worldImage, {}, &timer);
                renderer.encode(*ctx, enc, cam, grid, cs->fine, cs->hybridImage, {}, &timer);
            });
            std::swap(cs->detailPrevious, cs->detailCurrent);
        }

        std::map<std::string, double> ms;
        bool complete = true;
        for (const gpu::PassResult& p : timer.collect(*ctx)) {
            if (!p.gpuMs) {
                complete = false;
                break;
            }
            ms[stageOf(p.name)] += *p.gpuMs;
        }
        if (f >= 2 && complete) {
            for (const auto& [k, v] : ms) msTotal[k] += v;
            ++timedFrames;
        }

        const bool last = f == o.frames - 1;
        if (o.pngEvery > 0 && (f % o.pngEvery == 0 || last)) {
            for (auto& cs : cams) {
                char name[96];
                std::snprintf(name, sizeof(name), "cam%s_world_f%04d.png", cs->name.c_str(), f);
                png::writeGray(base + name, o.width, o.height, render::toGray8(cs->worldImage.readBack(*ctx)));
                std::snprintf(name, sizeof(name), "cam%s_hybrid_f%04d.png", cs->name.c_str(), f);
                png::writeGray(base + name, o.width, o.height, render::toGray8(cs->hybridImage.readBack(*ctx)));
                pngs += 2;
            }
        }
        if (last) {
            // after the swap, detailPrevious holds this frame's detail layer
            const std::vector<float> d = cams[0]->detailPrevious.readBack(*ctx);
            double sum = 0.0;
            for (float v : d) {
                lastMaxDetail = std::max(lastMaxDetail, double(std::abs(v)));
                sum += std::abs(v);
            }
            lastMeanAbsDetail = d.empty() ? 0.0 : sum / double(d.size());
        }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::string text;
    char line[512];
    std::snprintf(line, sizeof(line),
                  "GPU: %s (%s); world %u^3 (cell %.3f m); froxels %ux%ux%u, 2 cameras; %d frames, dt %.4f s; PNGs %d\n",
                  ctx->info().name.c_str(), ctx->info().backend.c_str(), ws.n, ws.cellSize, grid.nx, grid.ny, grid.nz,
                  o.frames, ws.dt, pngs);
    text += line;
    std::snprintf(line, sizeof(line), "transport: decay %.3f, source scale %.3f; detail strength %.2f; impulse %s\n",
                  o.transport.decay, o.transport.sourceScale, o.detailStrength, o.impulse ? "at half time" : "off");
    text += line;
    if (timedFrames > 0) {
        const double n = double(timedFrames);
        std::snprintf(line, sizeof(line),
                      "GPU ms per frame: world %.3f; both cameras: sampling %.3f, turbulence %.3f, transport %.3f, "
                      "compose %.3f, render %.3f\n",
                      msTotal["world"] / n, msTotal["sampling"] / n, msTotal["turbulence"] / n,
                      msTotal["transport"] / n, msTotal["compose"] / n, msTotal["render"] / n);
        text += line;
    } else {
        text += "GPU ms per frame unavailable (no timestamp support or no fully timed frame)\n";
    }
    std::snprintf(line, sizeof(line), "last frame, camera A: detail |D| max %.4g, mean %.4g\nwall time %.1f s\n",
                  lastMaxDetail, lastMeanAbsDetail, secs);
    text += line;
    std::fputs(text.c_str(), stdout);
    if (FILE* s = std::fopen((base + "froxel_app_summary.txt").c_str(), "w")) {
        std::fputs(text.c_str(), s);
        std::fclose(s);
    }
    return 0;
}
