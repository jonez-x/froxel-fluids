#include "transport/transport.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ff::transport {

namespace {

std::size_t flatIndex(const camera::FroxelGrid& grid, uint32_t i, uint32_t j, uint32_t k) {
    return i + std::size_t(grid.nx) * (j + std::size_t(grid.ny) * k);
}

std::size_t cellCount(const camera::FroxelGrid& grid) {
    return std::size_t(grid.nx) * grid.ny * grid.nz;
}

float trilinear(std::span<const float> values, const camera::FroxelGrid& grid,
                const camera::TrilinearStencil& stencil) {
    const glm::uvec3 low = stencil.lo;
    const glm::uvec3 high = stencil.hi;
    const glm::vec3 w = stencil.weights;

    const float bottomFront = glm::mix(values[flatIndex(grid, low.x, low.y, low.z)],
                                       values[flatIndex(grid, high.x, low.y, low.z)], w.x);
    const float topFront = glm::mix(values[flatIndex(grid, low.x, high.y, low.z)],
                                    values[flatIndex(grid, high.x, high.y, low.z)], w.x);
    const float bottomBack = glm::mix(values[flatIndex(grid, low.x, low.y, high.z)],
                                      values[flatIndex(grid, high.x, low.y, high.z)], w.x);
    const float topBack = glm::mix(values[flatIndex(grid, low.x, high.y, high.z)],
                                   values[flatIndex(grid, high.x, high.y, high.z)], w.x);

    const float front = glm::mix(bottomFront, topFront, w.y);
    const float back = glm::mix(bottomBack, topBack, w.y);

    return glm::mix(front, back, w.z);
}

float worldDensityAt(std::span<const float> density, const camera::Camera& cam, const camera::FroxelGrid& grid,
                     glm::vec3 position, float fallback) {
    const camera::FroxelCoord coord = grid.worldToFroxel(cam, position);
    if (!coord.inside) {
        return fallback;
    }

    const glm::vec3 first(0.5f);
    const glm::vec3 last = glm::vec3(float(grid.nx), float(grid.ny), float(grid.nz)) - 0.5f;
    const glm::vec3 uvw = glm::clamp(coord.uvw, first, last);

    return trilinear(density, grid, camera::historyStencil(grid, uvw));
}

void checkSize(std::size_t size, std::size_t expected, const std::string& name) {
    if (size != expected) {
        throw std::invalid_argument(name + " has the wrong number of values");
    }
}

}

std::vector<float> transportStep(const camera::CameraHistory& history, const Settings& s,
                                 const FroxelFields& fields, std::span<const float> previous) {
    const camera::Camera& cam = history.current().camera;
    const camera::FroxelGrid& grid = history.current().grid;
    const std::size_t count = cellCount(grid);

    const bool hasDensity = !fields.worldDensity.empty();
    const bool hasDetail = !fields.detailVelocity.empty();

    for (int axis = 0; axis < 3; ++axis) {
        checkSize(fields.velocity[axis].size(), count, "velocity");
    }
    if (hasDensity) {
        checkSize(fields.worldDensity.size(), count, "worldDensity");
    }
    if (hasDetail) {
        checkSize(fields.detailVelocity.size(), count, "detailVelocity");
    }
    if (history.hasHistory()) {
        checkSize(previous.size(), cellCount(history.previous()->grid), "previous");
    }

    std::vector<float> result(count, 0.0f);

    for (uint32_t k = 0; k < grid.nz; ++k) {
        for (uint32_t j = 0; j < grid.ny; ++j) {
            for (uint32_t i = 0; i < grid.nx; ++i) {
                const std::size_t index = flatIndex(grid, i, j, k);
                const glm::vec3 position = grid.froxelCenter(cam, i, j, k);

                glm::vec3 worldVelocity;
                worldVelocity.x = fields.velocity[0][index];
                worldVelocity.y = fields.velocity[1][index];
                worldVelocity.z = fields.velocity[2][index];

                glm::vec3 detailVelocity(0.0f);
                if (hasDetail) {
                    detailVelocity = glm::vec3(fields.detailVelocity[index]);
                }

                const glm::vec3 backtraced = position - s.dt * (worldVelocity + detailVelocity);

                camera::HistoryCoord old;
                if (backtraced == position) {
                    old = camera::reprojectCenter(history, i, j, k);
                } else {
                    old = camera::worldToPrevious(history, backtraced);
                }

                float detail = 0.0f;
                if (old.sampleable) {
                    const camera::FroxelGrid& oldGrid = history.previous()->grid;
                    const camera::TrilinearStencil stencil = camera::historyStencil(oldGrid, old.uvw);
                    detail = trilinear(previous, oldGrid, stencil) * s.decay;
                }

                if (hasDensity) {
                    const float density = fields.worldDensity[index];

                    if (hasDetail && s.sourceScale != 0.0f) {
                        const glm::vec3 displaced = position - s.dt * detailVelocity;
                        const float displacedDensity = worldDensityAt(fields.worldDensity, cam, grid, displaced, density);
                        detail += s.sourceScale * (displacedDensity - density);
                    }

                    detail = std::max(detail, -density);
                }

                result[index] = detail;
            }
        }
    }

    return result;
}

}
