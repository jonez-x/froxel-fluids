fn trilinear(field: texture_3d<f32>, uvw: vec3<f32>) -> f32 {
    let last = vec3<i32>(textureDimensions(field)) - vec3<i32>(1);
    let q = clamp(uvw - vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(last));
    let lo = vec3<i32>(floor(q));
    let hi = min(lo + vec3<i32>(1), last);
    let w = q - vec3<f32>(lo);
    let c00 = mix(textureLoad(field, lo, 0).x, textureLoad(field, vec3<i32>(hi.x, lo.y, lo.z), 0).x, w.x);
    let c10 = mix(textureLoad(field, vec3<i32>(lo.x, hi.y, lo.z), 0).x, textureLoad(field, vec3<i32>(hi.x, hi.y, lo.z), 0).x, w.x);
    let c01 = mix(textureLoad(field, vec3<i32>(lo.x, lo.y, hi.z), 0).x, textureLoad(field, vec3<i32>(hi.x, lo.y, hi.z), 0).x, w.x);
    let c11 = mix(textureLoad(field, vec3<i32>(lo.x, hi.y, hi.z), 0).x, textureLoad(field, hi, 0).x, w.x);
    return max(0.0, mix(mix(c00, c10, w.y), mix(c01, c11, w.y), w.z));
}

const lightRay = vec3<f32>(-0.6, 1.0, 0.35);
const lightSlope = lightRay.xz;

fn light_base_range(worldSize: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(-max(lightSlope, vec2<f32>(0.0)) * worldSize.y,
                     worldSize.xz - min(lightSlope, vec2<f32>(0.0)) * worldSize.y);
}
