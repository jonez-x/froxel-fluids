#include "world/world_volumes.hpp"

#include <stdexcept>

namespace ff::world {

gpu::WorldGridGeometry macFaceGeometry(const gpu::WorldGridGeometry& cells, int axis) {
    if (axis < 0 || axis > 2) throw std::invalid_argument("macFaceGeometry: axis must be 0, 1 or 2");
    gpu::WorldGridGeometry g = cells;
    g.origin[axis] -= 0.5f * cells.cellSize;
    return g;
}

WorldVolumes uploadWorldFields(const gpu::GpuContext& ctx, const WorldFieldsCpu& f) {
    const gpu::Extent3D e{f.n, f.n, f.n};
    const gpu::WorldGridGeometry cells{f.origin, f.cellSize};
    cells.validate(e);
    WorldVolumes v{gpu::FloatVolume(ctx, e, "world density"),
                   {gpu::FloatVolume(ctx, e, "world velocity x"), gpu::FloatVolume(ctx, e, "world velocity y"),
                    gpu::FloatVolume(ctx, e, "world velocity z")},
                   gpu::FloatVolume(ctx, e, "world vorticity"),
                   cells,
                   {cells, cells, cells}};
    updateWorldFields(ctx, f, v);
    return v;
}

void updateWorldFields(const gpu::GpuContext& ctx, const WorldFieldsCpu& f, WorldVolumes& v) {
    v.density.upload(ctx, f.density);
    for (int a = 0; a < 3; ++a) v.velocity[a].upload(ctx, f.velocity[a]);
    v.vorticity.upload(ctx, f.vorticity);
}

}  // namespace ff::world
