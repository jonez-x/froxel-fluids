// Vorticity omega = curl u at the cell centers (central differences of cell-centered velocity,
// one-sided at the walls through clamping) and its magnitude.
@group(0) @binding(1) var u: texture_3d<f32>;
@group(0) @binding(2) var v: texture_3d<f32>;
@group(0) @binding(3) var w: texture_3d<f32>;
@group(0) @binding(4) var omegaX: texture_storage_3d<r32float, write>;
@group(0) @binding(5) var omegaY: texture_storage_3d<r32float, write>;
@group(0) @binding(6) var omegaZ: texture_storage_3d<r32float, write>;
@group(0) @binding(7) var omegaLength: texture_storage_3d<r32float, write>;

fn cell_velocity(c: vec3<i32>) -> vec3<f32> {
  let n = vec3<i32>(i32(S.n) - 1);
  let q = clamp(c, vec3<i32>(0), n);
  return 0.5 * vec3<f32>(ld(u, q) + ld(u, q + vec3<i32>(1, 0, 0)),
                         ld(v, q) + ld(v, q + vec3<i32>(0, 1, 0)),
                         ld(w, q) + ld(w, q + vec3<i32>(0, 0, 1)));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= vec3<u32>(S.n))) { return; }
  let c = vec3<i32>(id);
  let ex = vec3<i32>(1, 0, 0);
  let ey = vec3<i32>(0, 1, 0);
  let ez = vec3<i32>(0, 0, 1);
  let inv = 1.0 / (2.0 * S.h);
  let dx = (cell_velocity(c + ex) - cell_velocity(c - ex)) * inv;  // d u / dx
  let dy = (cell_velocity(c + ey) - cell_velocity(c - ey)) * inv;
  let dz = (cell_velocity(c + ez) - cell_velocity(c - ez)) * inv;
  let omega = vec3<f32>(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
  textureStore(omegaX, c, vec4<f32>(omega.x, 0.0, 0.0, 0.0));
  textureStore(omegaY, c, vec4<f32>(omega.y, 0.0, 0.0, 0.0));
  textureStore(omegaZ, c, vec4<f32>(omega.z, 0.0, 0.0, 0.0));
  textureStore(omegaLength, c, vec4<f32>(length(omega), 0.0, 0.0, 0.0));
}
