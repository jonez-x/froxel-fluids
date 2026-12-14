// World fields at the froxel centers of one camera: density and the three
// velocity components, each one froxel volume, sampled with the froxel grid module's
// gpu::FroxelDensityBatch (trilinear, clamped inside the world box, zero outside; one pass per field).
#pragma once

#include "camera/froxel_grid.hpp"
#include "gpu/froxel_batch.hpp"
#include "world/world_volumes.hpp"

#include <array>

namespace ff::world {

struct FroxelWorldFields {
    FroxelWorldFields(const gpu::GpuContext& ctx, const camera::FroxelGrid& grid);

    camera::FroxelGrid grid;
    gpu::FloatVolume density;
    std::array<gpu::FloatVolume, 3> velocity;
};

class FroxelWorldSampler {
public:
    explicit FroxelWorldSampler(const gpu::GpuContext& ctx) : batch_(ctx) {}

    // Records 4 passes (density, u_x, u_y, u_z) into the caller's encoder; no submit.
    void encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const WorldVolumes& world,
                const camera::Camera& cam, FroxelWorldFields& out, gpu::GpuTimer* timer = nullptr);
    // Same, in its own encoder, submitted.
    void dispatch(const gpu::GpuContext& ctx, const WorldVolumes& world, const camera::Camera& cam,
                  FroxelWorldFields& out, gpu::GpuTimer* timer = nullptr);

private:
    gpu::FroxelDensityBatch batch_;
};

}  // namespace ff::world
