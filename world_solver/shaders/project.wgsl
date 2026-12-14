// Projection: subtract the pressure gradient from the interior faces; wall faces stay zero.
@group(0) @binding(1) var u: texture_3d<f32>;
@group(0) @binding(2) var v: texture_3d<f32>;
@group(0) @binding(3) var w: texture_3d<f32>;
@group(0) @binding(4) var pressure: texture_3d<f32>;
@group(0) @binding(5) var uOut: texture_storage_3d<r32float, write>;
@group(0) @binding(6) var vOut: texture_storage_3d<r32float, write>;
@group(0) @binding(7) var wOut: texture_storage_3d<r32float, write>;

fn projected(axis: u32, c: vec3<i32>, value: f32) -> f32 {
  if (face_on_wall(axis, c)) { return 0.0; }
  let wall = face_solid(axis, c);
  if (wall.w > 0.0) { return wall[axis]; }  // a face of a solid keeps the wall velocity
  var e = vec3<i32>(0);
  e[axis] = 1;
  return value - (ld(pressure, c) - ld(pressure, c - e)) / S.h;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = vec3<i32>(id);
  if (face_in_range(0u, c)) { textureStore(uOut, c, vec4<f32>(projected(0u, c, ld(u, c)), 0.0, 0.0, 0.0)); }
  if (face_in_range(1u, c)) { textureStore(vOut, c, vec4<f32>(projected(1u, c, ld(v, c)), 0.0, 0.0, 0.0)); }
  if (face_in_range(2u, c)) { textureStore(wOut, c, vec4<f32>(projected(2u, c, ld(w, c)), 0.0, 0.0, 0.0)); }
}
