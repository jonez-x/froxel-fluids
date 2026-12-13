#pragma once

#include "camera/froxel_grid.hpp"
#include "gpu/buffer.hpp"
#include "gpu/compute.hpp"
#include "gpu/float_volume.hpp"
#include "gpu/froxel_density.hpp"
#include "gpu/solids.hpp"
#include "gpu/timer.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace ff::render {

enum class ViewMode : uint32_t { Smoke, Opacity, DensitySlice };

struct WorldDensity {
    const gpu::FloatVolume& density;
    gpu::WorldGridGeometry geometry;
    const gpu::FloatVolume* lightOpticalDepth = nullptr;
};

class WorldLightCache {
public:
    explicit WorldLightCache(const gpu::GpuContext& ctx);
    //Update once per world step and use the cache for all cameras before overwriting it.
    WorldDensity encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const WorldDensity& world);

private:
    gpu::ComputeProgram program_;
    std::optional<gpu::FloatVolume> opticalDepth_;
};

//Top row first, x fastest, Depth is axial (+infinity for sky), radiance is linear.
struct ScenePixel {
    float depth;
    float radiance;
};

struct RenderSettings {
    float extinction = 0.9f;
    uint32_t stepsPerSlice = 2;
    float maxDepth = 30.0f;
    float lightHeight = 8.0f;
    ViewMode viewMode = ViewMode::Smoke;
    uint32_t sliceIndex = 0;
    bool showFloor = false;
    bool singleScattering = false;
    bool studioBackdrop = false;
    bool densityRelief = false;
    glm::vec2 outletCenter{0.0f};
    float outletRadius = 0.0f;
    std::vector<gpu::Solid> solids;
};

class RenderTarget {
public:
    RenderTarget(const gpu::GpuContext& ctx, uint32_t width, uint32_t height);
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    const gpu::GpuBuffer& buffer() const { return buffer_; }
    std::vector<float> readBack(const gpu::GpuContext& ctx) const;

private:
    uint32_t width_, height_;
    gpu::GpuBuffer buffer_;
};

class FroxelRenderer {
public:
    explicit FroxelRenderer(const gpu::GpuContext& ctx);
//Supply total density on the camera grid, including the base smoke exactly once.
    void encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const camera::Camera& cam,
                const camera::FroxelGrid& grid, const gpu::FloatVolume& density, RenderTarget& target,
                const RenderSettings& settings = {}, gpu::GpuTimer* timer = nullptr,
                const WorldDensity* world = nullptr, const gpu::GpuBuffer* opaqueScene = nullptr);
    void render(const gpu::GpuContext& ctx, const camera::Camera& cam, const camera::FroxelGrid& grid,
                const gpu::FloatVolume& density, RenderTarget& target, const RenderSettings& settings = {},
                gpu::GpuTimer* timer = nullptr, const WorldDensity* world = nullptr,
                const gpu::GpuBuffer* opaqueScene = nullptr);

private:
    gpu::ComputeProgram program_;
    gpu::GpuBuffer emptyScene_;
};

std::vector<uint8_t> toGray8(const std::vector<float>& radiance);

}
