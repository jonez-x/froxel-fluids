#include "render/froxel_renderer.hpp"

#include "gpu/froxel_mapping.hpp"

#include <ff_render_shaders.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace ff::render {
namespace {

struct alignas(16) ParamsGpu {
    camera::FroxelUniform camera;
    uint32_t width, height, stepsPerSlice, viewMode;
    float extinction, maxDepth, lightHeight;
    uint32_t sliceIndex;
    uint32_t hasWorld, hasScene, showFloor, singleScattering;
    float worldOrigin[3], cellSize;
    uint32_t studioBackdrop, densityRelief, hasLightCache;
    float floorFilterHeight;
    float outletCenter[2], outletRadius, outletPadding;
    uint32_t solidCount, solidPad[3];
    gpu::Solid solids[gpu::maxSolids];
};
static_assert(offsetof(ParamsGpu, width) == 160);
static_assert(offsetof(ParamsGpu, worldOrigin) == 208 && offsetof(ParamsGpu, studioBackdrop) == 224);
static_assert(offsetof(ParamsGpu, outletCenter) == 240 && offsetof(ParamsGpu, solidCount) == 256);
static_assert(offsetof(ParamsGpu, solids) == 272 && sizeof(ParamsGpu) == 272 + gpu::maxSolids * 48);
static_assert(sizeof(ScenePixel) == 2 * sizeof(float));

std::string withVolumeSampling(std::string_view kernel) {
    std::string shader(gpu::solidsWgsl);
    shader += '\n';
    shader.append(render_shaders::volume_sampling_wgsl);
    shader += '\n';
    shader.append(kernel);
    return shader;
}

gpu::Extent3D lightExtent(gpu::Extent3D world) {
    const uint32_t x = world.x + uint32_t(std::ceil(0.6 * world.y)) + 1u;
    const uint32_t z = world.z + uint32_t(std::ceil(0.35 * world.y)) + 1u;
    return {std::min(x, 256u), std::min(world.y + 1u, 256u), std::min(z, 256u)};
}

uint64_t targetBytes(const gpu::GpuContext& ctx, uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) throw std::invalid_argument("RenderTarget: empty image");
    WGPULimits limits{};
    if (wgpuDeviceGetLimits(ctx.device(), &limits) != WGPUStatus_Success)
        throw std::runtime_error("RenderTarget: device limits unavailable");
    const uint64_t pixels = uint64_t(width) * height;
    const uint64_t maxAxis = uint64_t(limits.maxComputeWorkgroupsPerDimension) * 8;
    if (width > maxAxis || height > maxAxis || pixels > std::numeric_limits<uint32_t>::max() ||
        pixels > std::min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) / sizeof(float))
        throw std::invalid_argument("RenderTarget: image exceeds the device's storage or dispatch limits");
    return pixels * sizeof(float);
}

}

WorldLightCache::WorldLightCache(const gpu::GpuContext& ctx)
    : program_(ctx, "directional smoke optical depth", withVolumeSampling(render_shaders::light_cache_wgsl),
               {gpu::BindingKind::Uniform, gpu::BindingKind::Texture3D, gpu::BindingKind::StorageTexture3D}) {}

WorldDensity WorldLightCache::encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const WorldDensity& world) {
    if (!encoder) throw std::invalid_argument("WorldLightCache: missing encoder");
    world.density.validate(ctx, WGPUTextureUsage_TextureBinding);
    world.geometry.validate(world.density.size());
    const auto extent = lightExtent(world.density.size());
    if (!opticalDepth_ || opticalDepth_->size().x != extent.x || opticalDepth_->size().y != extent.y ||
        opticalDepth_->size().z != extent.z)
        opticalDepth_.emplace(ctx, extent, "shared optical depth towards the light");
    const gpu::GpuBuffer params(ctx, 16, WGPUBufferUsage_Uniform, "light cache geometry");
    params.write(ctx, &world.geometry.cellSize, sizeof(float));
    const gpu::Binding bindings[] = {gpu::Binding::of(params), gpu::Binding::of(world.density.view()),
                                     gpu::Binding::of(opticalDepth_->view())};
    program_.encode(ctx, encoder, bindings, {(extent.x + 7u) / 8u, 1, (extent.z + 7u) / 8u});
    return {world.density, world.geometry, &*opticalDepth_};
}

RenderTarget::RenderTarget(const gpu::GpuContext& ctx, uint32_t width, uint32_t height)
    : width_(width), height_(height),
      buffer_(ctx, targetBytes(ctx, width, height), WGPUBufferUsage_Storage, "render target") {}

std::vector<float> RenderTarget::readBack(const gpu::GpuContext& ctx) const {
    return buffer_.readAs<float>(ctx, size_t(width_) * height_);
}

FroxelRenderer::FroxelRenderer(const gpu::GpuContext& ctx)
    : program_(ctx, "froxel_render", gpu::withFroxelMapping(withVolumeSampling(render_shaders::raymarch_wgsl)),
               {gpu::BindingKind::Uniform, gpu::BindingKind::Texture3D, gpu::BindingKind::Storage,
                gpu::BindingKind::Texture3D, gpu::BindingKind::ReadOnlyStorage, gpu::BindingKind::Texture3D}),
      emptyScene_(ctx, sizeof(ScenePixel), WGPUBufferUsage_Storage, "unused scene input") {}

void FroxelRenderer::encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const camera::Camera& cam,
                            const camera::FroxelGrid& grid, const gpu::FloatVolume& density, RenderTarget& target,
                            const RenderSettings& s, gpu::GpuTimer* timer, const WorldDensity* world,
                            const gpu::GpuBuffer* opaqueScene) {
    if (!encoder) throw std::invalid_argument("FroxelRenderer: missing command encoder");
    const gpu::Extent3D e = density.size();
    if (e.x != grid.nx || e.y != grid.ny || e.z != grid.nz)
        throw std::invalid_argument("FroxelRenderer: density volume does not match the froxel grid");
    grid.validate();
    if (s.stepsPerSlice == 0 || s.stepsPerSlice > std::numeric_limits<uint32_t>::max() / grid.nz ||
        !std::isfinite(s.extinction) || s.extinction < 0 || !std::isfinite(s.lightHeight) ||
        s.lightHeight <= 0 || !std::isfinite(s.maxDepth) || s.maxDepth < 0 ||
        !std::isfinite(s.outletRadius) || s.outletRadius < 0.0f || !std::isfinite(s.outletCenter.x) ||
        !std::isfinite(s.outletCenter.y) || s.viewMode > ViewMode::DensitySlice ||
        (s.viewMode == ViewMode::DensitySlice && s.sliceIndex >= grid.nz))
        throw std::invalid_argument("FroxelRenderer: invalid settings");
    density.validate(ctx, WGPUTextureUsage_TextureBinding);
    if (s.singleScattering && !world)
        throw std::invalid_argument("FroxelRenderer: single scattering needs world density");
    if (opaqueScene && (!opaqueScene->get() || opaqueScene->get() == target.buffer().get() ||
                        !(wgpuBufferGetUsage(opaqueScene->get()) & WGPUBufferUsage_Storage) ||
                        opaqueScene->size() / sizeof(ScenePixel) < uint64_t(target.width()) * target.height()))
        throw std::invalid_argument("FroxelRenderer: scene needs a separate storage buffer covering every pixel");
    ParamsGpu p{};
    p.camera = camera::makeUniform(cam, grid);
    p.width = target.width();
    p.height = target.height();
    p.stepsPerSlice = s.stepsPerSlice;
    p.viewMode = static_cast<uint32_t>(s.viewMode);
    p.extinction = s.extinction;
    p.maxDepth = s.maxDepth;
    p.lightHeight = s.lightHeight;
    p.sliceIndex = s.sliceIndex;
    p.showFloor = s.showFloor;
    p.singleScattering = s.singleScattering;
    p.studioBackdrop = s.studioBackdrop;
    p.densityRelief = s.densityRelief;
    p.outletRadius = s.outletRadius;
    p.outletCenter[0] = s.outletCenter.x;
    p.outletCenter[1] = s.outletCenter.y;
    p.hasScene = opaqueScene != nullptr;
    if (s.solids.size() > gpu::maxSolids) throw std::invalid_argument("FroxelRenderer: at most 8 solids");
    p.solidCount = uint32_t(s.solids.size());
    for (size_t i = 0; i < s.solids.size(); ++i) p.solids[i] = s.solids[i];
    if (world) {
        world->density.validate(ctx, WGPUTextureUsage_TextureBinding);
        world->geometry.validate(world->density.size());
        if (world->lightOpticalDepth) {
            world->lightOpticalDepth->validate(ctx, WGPUTextureUsage_TextureBinding);
            const auto expected = lightExtent(world->density.size());
            const auto actual = world->lightOpticalDepth->size();
            if (expected.x != actual.x || expected.y != actual.y || expected.z != actual.z)
                throw std::invalid_argument("FroxelRenderer: invalid light cache dimensions for world");
            p.hasLightCache = 1u;
        }
        p.hasWorld = 1;
        for (int i = 0; i < 3; ++i) p.worldOrigin[i] = world->geometry.origin[i];
        p.cellSize = world->geometry.cellSize;
        if (s.showFloor && cam.position.y >= 0.0f && world->geometry.origin.y == 0.0f) {
            const glm::vec2 tangent(cam.aspect * p.camera.tanHalfFovY, p.camera.tanHalfFovY);
            const glm::vec2 farCell = 2.0f * cam.zFar * tangent / glm::vec2(grid.nx, grid.ny);
            const float depthStep = cam.zFar - grid.sliceDepth(cam, float(grid.nz - 1));
            const glm::vec2 up(std::abs(p.camera.invView[1]), std::abs(p.camera.invView[5]));
            p.floorFilterHeight = glm::dot(up, farCell) +
                depthStep * (glm::dot(up, tangent) + std::abs(p.camera.invView[9]));
        }
    }
    // Each camera needs its own parameters until the shared encoder is submitted.
    const gpu::GpuBuffer params(ctx, sizeof(p), WGPUBufferUsage_Uniform, "froxel render params");
    params.write(ctx, &p, sizeof(p));
    const gpu::Binding b[] = {gpu::Binding::of(params), gpu::Binding::of(density.view()),
                              gpu::Binding::of(target.buffer()), gpu::Binding::of(world ? world->density.view() : density.view()),
                              gpu::Binding::of(opaqueScene ? *opaqueScene : emptyScene_),
                              gpu::Binding::of(world && world->lightOpticalDepth ? world->lightOpticalDepth->view() : density.view())};
    program_.encode(ctx, encoder, b, gpu::workgroups({target.width(), target.height(), 1}, 8, 1), timer);
}

void FroxelRenderer::render(const gpu::GpuContext& ctx, const camera::Camera& cam, const camera::FroxelGrid& grid,
                            const gpu::FloatVolume& density, RenderTarget& target, const RenderSettings& s,
                            gpu::GpuTimer* timer, const WorldDensity* world, const gpu::GpuBuffer* opaqueScene) {
    gpu::submit(ctx, "froxel render", [&](WGPUCommandEncoder enc) {
        encode(ctx, enc, cam, grid, density, target, s, timer, world, opaqueScene);
    });
}

std::vector<uint8_t> toGray8(const std::vector<float>& radiance) {
    std::vector<uint8_t> px(radiance.size());
    for (size_t i = 0; i < px.size(); ++i)
        px[i] = uint8_t(std::lround(255.0 * std::pow(std::clamp(double(radiance[i]), 0.0, 1.0), 1.0 / 2.2)));
    return px;
}

}
