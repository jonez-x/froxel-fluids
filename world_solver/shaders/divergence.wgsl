// Divergence of the face velocities per cell.
@group(0) @binding(1) var u: texture_3d<f32>;
@group(0) @binding(2) var v: texture_3d<f32>;
@group(0) @binding(3) var w: texture_3d<f32>;
@group(0) @binding(4) var divergenceOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= vec3<u32>(S.n))) { return; }
  let c = vec3<i32>(id);
  let d = (ld(u, c + vec3<i32>(1, 0, 0)) - ld(u, c) + ld(v, c + vec3<i32>(0, 1, 0)) - ld(v, c) +
           ld(w, c + vec3<i32>(0, 0, 1)) - ld(w, c)) / S.h;
  textureStore(divergenceOut, c, vec4<f32>(d, 0.0, 0.0, 0.0));
}
