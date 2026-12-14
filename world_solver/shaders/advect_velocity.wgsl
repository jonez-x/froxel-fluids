// Semi-Lagrangian advection of the face velocities (Stam 1999): each face traces back along the
// interpolated MAC velocity and samples its own component there. Wall faces stay zero.
@group(0) @binding(1) var u: texture_3d<f32>;
@group(0) @binding(2) var v: texture_3d<f32>;
@group(0) @binding(3) var w: texture_3d<f32>;
@group(0) @binding(4) var uOut: texture_storage_3d<r32float, write>;
@group(0) @binding(5) var vOut: texture_storage_3d<r32float, write>;
@group(0) @binding(6) var wOut: texture_storage_3d<r32float, write>;

fn advected(axis: u32, c: vec3<i32>) -> f32 {
  if (face_on_wall(axis, c)) { return 0.0; }
  let wall = face_solid(axis, c);
  if (wall.w > 0.0) { return wall[axis]; }
  let x =face_position(axis, c);
  let xb = x - S.dt * velocity_at(u, v, w, x);
  if (axis == 0u) { return sample_lattice(u, xb, face_offset(0u)); }
  if (axis == 1u) { return sample_lattice(v, xb, face_offset(1u)); }
  return sample_lattice(w, xb, face_offset(2u));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = vec3<i32>(id);
  if (face_in_range(0u, c)) { textureStore(uOut, c, vec4<f32>(advected(0u, c), 0.0, 0.0, 0.0)); }
  if (face_in_range(1u, c)) { textureStore(vOut, c, vec4<f32>(advected(1u, c), 0.0, 0.0, 0.0)); }
  if (face_in_range(2u, c)) { textureStore(wOut, c, vec4<f32>(advected(2u, c), 0.0, 0.0, 0.0)); }
}
