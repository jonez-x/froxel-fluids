#include "world/froxel_world.hpp"

namespace ff::world {
namespace {

gpu::Extent3D extent(const camera::FroxelGrid& g) { return {g.nx, g.ny, g.nz}; }

std::array<gpu::FroxelDensityJob, 4> jobs(const WorldVolumes& w, const camera::Camera& cam, FroxelWorldFields& out) {
    return {{{cam, out.grid, &w.density, w.cells, &out.density},
             {cam, out.grid, &w.velocity[0], w.velocityGeometry[0], &out.velocity[0]},
             {cam, out.grid, &w.velocity[1], w.velocityGeometry[1], &out.velocity[1]},
             {cam, out.grid, &w.velocity[2], w.velocityGeometry[2], &out.velocity[2]}}};
}

}  // namespace

FroxelWorldFields::FroxelWorldFields(const gpu::GpuContext& ctx, const camera::FroxelGrid& g)
    : grid(g),
      density(ctx, extent(g), "froxel world density"),
      velocity{gpu::FloatVolume(ctx, extent(g), "froxel world velocity x"),
               gpu::FloatVolume(ctx, extent(g), "froxel world velocity y"),
               gpu::FloatVolume(ctx, extent(g), "froxel world velocity z")} {}

void FroxelWorldSampler::encode(const gpu::GpuContext& ctx, WGPUCommandEncoder encoder, const WorldVolumes& world,
                                const camera::Camera& cam, FroxelWorldFields& out, gpu::GpuTimer* timer) {
    const auto j = jobs(world, cam, out);
    batch_.encode(ctx, encoder, j, timer);
}

void FroxelWorldSampler::dispatch(const gpu::GpuContext& ctx, const WorldVolumes& world, const camera::Camera& cam,
                                  FroxelWorldFields& out, gpu::GpuTimer* timer) {
    const auto j = jobs(world, cam, out);
    batch_.dispatch(ctx, j, timer);
}

}  // namespace ff::world
