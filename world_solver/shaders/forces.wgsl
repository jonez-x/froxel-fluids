// Body forces on the faces: buoyancy (Fedkiw 2001: up with temperature, down with density),
// vorticity confinement (eps h (N x omega), averaged from the two adjacent cells), source velocity,
// one-shot impulses. Wall faces are set to zero.
@group(0) @binding(1) var u: texture_3d<f32>;
@group(0) @binding(2) var v: texture_3d<f32>;
@group(0) @binding(3) var w: texture_3d<f32>;
@group(0) @binding(4) var density: texture_3d<f32>;
@group(0) @binding(5) var temperature: texture_3d<f32>;
@group(0) @binding(6) var omegaX: texture_3d<f32>;
@group(0) @binding(7) var omegaY: texture_3d<f32>;
@group(0) @binding(8) var omegaZ: texture_3d<f32>;
@group(0) @binding(9) var omegaLength: texture_3d<f32>;
@group(0) @binding(10) var uOut: texture_storage_3d<r32float, write>;
@group(0) @binding(11) var vOut: texture_storage_3d<r32float, write>;
@group(0) @binding(12) var wOut: texture_storage_3d<r32float, write>;

fn omega_at(c: vec3<i32>) -> vec3<f32> {
  let q = clampc(c, omegaX);
  return vec3<f32>(ld(omegaX, q), ld(omegaY, q), ld(omegaZ, q));
}

fn confinement_force(c: vec3<i32>) -> vec3<f32> {
  if (S.confinement == 0.0) { return vec3<f32>(0.0); }
  let ex = vec3<i32>(1, 0, 0);
  let ey = vec3<i32>(0, 1, 0);
  let ez = vec3<i32>(0, 0, 1);
  let L = omegaLength;
  let eta = vec3<f32>(ld(L, clampc(c + ex, L)) - ld(L, clampc(c - ex, L)),
                      ld(L, clampc(c + ey, L)) - ld(L, clampc(c - ey, L)),
                      ld(L, clampc(c + ez, L)) - ld(L, clampc(c - ez, L))) / (2.0 * S.h);
  let len = length(eta);
  if (len < 1e-6) { return vec3<f32>(0.0); }
  return S.confinement * S.h * cross(eta / len, omega_at(c));
}

fn buoyancy(c: vec3<i32>) -> f32 {
  let q = clampc(c, density);
  return S.buoyancyTemperature * ld(temperature, q) - S.buoyancyDensity * ld(density, q);
}

fn face_value(axis: u32, c: vec3<i32>) -> f32 {
  var value: f32;
  if (axis == 0u) { value = ld(u, c); } else if (axis == 1u) { value = ld(v, c); } else { value = ld(w, c); }
  if (face_on_wall(axis, c)) { return 0.0; }
  let wall = face_solid(axis, c);
  if (wall.w > 0.0) { return wall[axis]; }
  var e = vec3<i32>(0);
  e[axis] = 1;
  let below = c - e;  // the two cells sharing this face: below and c
  var accel = 0.5 * (confinement_force(below)[axis] + confinement_force(c)[axis]);
  if (axis == 1u) { accel += 0.5 * (buoyancy(below) + buoyancy(c)); }
  value += S.dt * accel;
  let x = face_position(axis, c);
  for (var s = 0u; s < S.sourceCount; s++) {
    if (S.sources[s].velocity.w > 0.0) {
      let f = clamp(falloff(x, S.sources[s].centerRadius) * S.dt * 8.0, 0.0, 1.0);
      value = mix(value, S.sources[s].velocity[axis], f);
    }
  }
  for (var s = 0u; s < S.impulseCount; s++) {
    value += S.impulses[s].velocity[axis] * falloff(x, S.impulses[s].centerRadius);
  }
  return value;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = vec3<i32>(id);
  if (face_in_range(0u, c)) { textureStore(uOut, c, vec4<f32>(face_value(0u, c), 0.0, 0.0, 0.0)); }
  if (face_in_range(1u, c)) { textureStore(vOut, c, vec4<f32>(face_value(1u, c), 0.0, 0.0, 0.0)); }
  if (face_in_range(2u, c)) { textureStore(wOut, c, vec4<f32>(face_value(2u, c), 0.0, 0.0, 0.0)); }
}
