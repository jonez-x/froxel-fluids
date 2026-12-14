// Compose pass: fine density = max(world density + detail, 0), one thread per froxel.
#pragma once

#include <string_view>

namespace ff::app {

inline constexpr std::string_view composeWgsl = R"WGSL(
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

}  // namespace ff::app
