// One Jacobi iteration of the pressure Poisson equation  lap p = div u  (pressure scaled so that the
// projection is u -= grad p). Walls: zero normal gradient (a neighbor outside counts as the cell itself).
@group(0) @binding(1) var pressureIn: texture_3d<f32>;
@group(0) @binding(2) var divergence: texture_3d<f32>;
@group(0) @binding(3) var pressureOut: texture_storage_3d<r32float, write>;

fn neighbor(c: vec3<i32>, d: vec3<i32>, own: f32) -> f32 {
  let q = c + d;
  if (any(q < vec3<i32>(0)) || any(q >= vec3<i32>(i32(S.n)))) { return own; }
  if (cell_solid(q).w > 0.0) { return own; }  // solid: zero normal gradient, like the box walls
  return ld(pressureIn, q);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= vec3<u32>(S.n))) { return; }
  let c = vec3<i32>(id);
  if (cell_solid(c).w > 0.0) {
    textureStore(pressureOut, c, vec4<f32>(0.0));
    return;
  }
  let p = ld(pressureIn, c);
  let sum = neighbor(c, vec3<i32>(1, 0, 0), p) + neighbor(c, vec3<i32>(-1, 0, 0), p) +
            neighbor(c, vec3<i32>(0, 1, 0), p) + neighbor(c, vec3<i32>(0, -1, 0), p) +
            neighbor(c, vec3<i32>(0, 0, 1), p) + neighbor(c, vec3<i32>(0, 0, -1), p);
  let next = (sum - S.h * S.h * ld(divergence, c)) / 6.0;
  textureStore(pressureOut, c, vec4<f32>(next, 0.0, 0.0, 0.0));
}
