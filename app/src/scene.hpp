// Scene of the integrated app: a rising smoke plume in a 16 m box, one orbiting and one fixed camera.
#pragma once

#include "camera/froxel_grid.hpp"
#include "world/world_solver.hpp"

#include <cmath>
#include <cstdint>

namespace ff::app {

// Camera A orbits the plume at 7 m distance, 0.4 rad/s.
inline camera::Camera cameraA(float time) {
    camera::Camera camera;
    const float angle = 0.4f * time;
    camera.position = {7.0f * std::sin(angle), 3.0f, 7.0f * std::cos(angle)};
    camera.yaw = -angle;
    camera.pitch = 0.05f;
    camera.zNear = 0.2f;
    camera.zFar = 30.0f;
    return camera;
}

// Camera B stands still and looks at the plume from above at 45 degrees.
inline camera::Camera cameraB(float) {
    camera::Camera camera;
    camera.position = {5.0f, 4.0f, 5.0f};
    camera.yaw = -0.7853982f;
    camera.pitch = -0.1f;
    camera.zNear = 0.2f;
    camera.zFar = 30.0f;
    return camera;
}

// World box x, z in [-8, 8] m, y in [0, 16] m, n cells per axis.
inline world::SolverSettings worldSettings(uint32_t n) {
    world::SolverSettings settings;
    settings.n = n;
    settings.cellSize = 16.0f / float(n);
    settings.origin = {-8.0f, 0.0f, -8.0f};
    return settings;
}

inline world::SmokeSource plumeSource() {
    world::SmokeSource source;
    source.center = {0.0f, 0.6f, 0.0f};
    source.radius = 0.9f;
    source.density = 3.0f;
    source.temperature = 5.0f;
    return source;
}

}  // namespace ff::app
