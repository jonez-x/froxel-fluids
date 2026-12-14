// World fields as GPU textures: the interface from the world solver (W1) to W2/W5/W6 (3D textures + world
// bounds and cell size). Produced by the GPU world solver (world/world_solver.hpp) or uploaded from
// CPU arrays (uploadWorldFields, e.g. from a stand-in field).
#pragma once

#include "gpu/float_volume.hpp"
#include "gpu/froxel_density.hpp"

#include <array>
#include <span>

namespace ff::world {

// All fields are scalar R32Float 3D textures with their own sampling geometry (lower corner of the
// sample lattice minus half a cell, cell size), as gpu::FroxelDensityBatch expects.
struct WorldVolumes {
    gpu::FloatVolume density;
    std::array<gpu::FloatVolume, 3> velocity;  // x, y, z components (cell-centered or MAC faces)
    gpu::FloatVolume vorticity;                // |curl u| per cell
    gpu::WorldGridGeometry cells;              // geometry of density and vorticity (cell-centered)
    std::array<gpu::WorldGridGeometry, 3> velocityGeometry;
};

// Geometry of the MAC face component on `axis` (0, 1, 2) for a grid with cell geometry `cells`:
// faces normal to the axis sit at whole multiples of h along it, so the face lattice is a
// cell-centered lattice shifted by -h/2 along the axis, with n + 1 samples on that axis.
gpu::WorldGridGeometry macFaceGeometry(const gpu::WorldGridGeometry& cells, int axis);

// Cell-centered fields on an n^3 grid with lower corner `origin` and cell size h, x fastest.
struct WorldFieldsCpu {
    uint32_t n = 0;
    float cellSize = 1.0f;
    glm::vec3 origin{0.0f};
    std::span<const float> density, velocity[3], vorticity;
};

// Uploads cell-centered fields (velocity cell-centered as well). Size per axis 1..256.
WorldVolumes uploadWorldFields(const gpu::GpuContext& ctx, const WorldFieldsCpu& fields);

// Re-uploads into existing volumes of the same size, e.g. once per frame.
void updateWorldFields(const gpu::GpuContext& ctx, const WorldFieldsCpu& fields, WorldVolumes& volumes);

}  // namespace ff::world
