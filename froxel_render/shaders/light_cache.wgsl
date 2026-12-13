struct LightParams { cellSize: f32, }
@group(0) @binding(0) var<uniform> light: LightParams;
@group(0) @binding(1) var worldDensity: texture_3d<f32>;
@group(0) @binding(2) var opticalDepth: texture_storage_3d<r32float, write>;

@compute @workgroup_size(8, 1, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(opticalDepth);
    if (id.x >= size.x || id.z >= size.z) { return; }
    let dims = vec3<f32>(textureDimensions(worldDensity));
    let span = light_base_range(dims);
    let base = mix(span.xy, span.zw, vec2<f32>(id.xz) / vec2<f32>(size.xz - vec2<u32>(1u)));
    let dy = dims.y / f32(size.y - 1u);
    let ds = dy * light.cellSize * length(lightRay);
    var tau = 0.0;
    textureStore(opticalDepth, vec3<u32>(id.x, size.y - 1u, id.z), vec4<f32>(0.0));
    for (var top = size.y - 1u; top > 0u; top--) {
        let y = (f32(top) - 0.5) * dy;
        let xz = base + y * lightSlope;
        if (all(xz >= vec2<f32>(0.0)) && all(xz <= dims.xz)) {
            tau += ds * trilinear(worldDensity, vec3<f32>(xz.x, y, xz.y));
        }
        textureStore(opticalDepth, vec3<u32>(id.x, top - 1u, id.z), vec4<f32>(tau));
    }
}
