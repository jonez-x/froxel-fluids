// World solver (W1): shared declarations, prepended to every kernel of this module.
// MAC grid with n^3 cells of size h, lower corner `origin`. Cell (i, j, k) is centered at
// origin + h (i + 0.5, j + 0.5, k + 0.5); the x-face (i, j, k) sits at origin + h (i, j + 0.5, k + 0.5)
// (i = 0 .. n), and likewise for y and z. Walls of the box are closed and free-slip.
// Every kernel reads one set of textures and writes another (ping-pong).

struct Source {
  centerRadius: vec4<f32>,   // xyz center, w radius
  amount: vec4<f32>,         // x density per second, y temperature per second
  velocity: vec4<f32>,       // xyz target velocity, w: 1 = the source sets velocity
}

struct SolverParams {
  origin: vec3<f32>,
  h: f32,
  n: u32,
  sourceCount: u32,
  impulseCount: u32,
  macCormackScalars: u32,
  dt: f32,
  buoyancyTemperature: f32,  // upward acceleration per unit temperature
  buoyancyDensity: f32,      // downward acceleration per unit density (smoke weight)
  confinement: f32,          // vorticity confinement epsilon
  densityKeep: f32,          // per step, 1 - dissipation * dt
  temperatureKeep: f32,
  topAbsorptionDt: f32,
  pad: f32,
  sources: array<Source, 8>,
  impulses: array<Source, 8>,  // centerRadius and velocity used
  solidCount: u32,             // solid obstacles (Solid is declared by gpu/solids.hpp), voxelized by cell center
  solidPad0: u32,
  solidPad1: u32,
  solidPad2: u32,
  solids: array<Solid, 8>,
}

@group(0) @binding(0) var<uniform> S: SolverParams;

// Tracer sponge above two-thirds of the box. The velocity boundary remains closed.
fn tracer_keep(cellY: u32) -> vec2<f32> {
  let ordinary = vec2<f32>(S.densityKeep, S.temperatureKeep);
  let height = (f32(cellY) + 0.5) / f32(S.n);
  if (S.topAbsorptionDt == 0.0 || height <= 2.0 / 3.0) { return ordinary; }
  let weight = smoothstep(2.0 / 3.0, 1.0, height);
  return ordinary * exp(-S.topAbsorptionDt * weight);
}

fn ld(t: texture_3d<f32>, c: vec3<i32>) -> f32 {
  return textureLoad(t, c, 0).x;
}

fn clampc(c: vec3<i32>, t: texture_3d<f32>) -> vec3<i32> {
  return clamp(c, vec3<i32>(0), vec3<i32>(textureDimensions(t)) - vec3<i32>(1));
}

// Trilinear sample of a lattice whose sample i sits at origin + h (i + off), clamped to the samples.
fn sample_lattice(t: texture_3d<f32>, x: vec3<f32>, off: vec3<f32>) -> f32 {
  let dims = vec3<i32>(textureDimensions(t));
  let g = clamp((x - S.origin) / S.h - off, vec3<f32>(0.0), vec3<f32>(dims - vec3<i32>(1)));
  let lo = vec3<i32>(floor(g));
  let hi = min(lo + vec3<i32>(1), dims - vec3<i32>(1));
  let w = g - vec3<f32>(lo);
  let c00 = mix(ld(t, vec3<i32>(lo.x, lo.y, lo.z)), ld(t, vec3<i32>(hi.x, lo.y, lo.z)), w.x);
  let c10 = mix(ld(t, vec3<i32>(lo.x, hi.y, lo.z)), ld(t, vec3<i32>(hi.x, hi.y, lo.z)), w.x);
  let c01 = mix(ld(t, vec3<i32>(lo.x, lo.y, hi.z)), ld(t, vec3<i32>(hi.x, lo.y, hi.z)), w.x);
  let c11 = mix(ld(t, vec3<i32>(lo.x, hi.y, hi.z)), ld(t, vec3<i32>(hi.x, hi.y, hi.z)), w.x);
  return mix(mix(c00, c10, w.y), mix(c01, c11, w.y), w.z);
}

fn face_offset(axis: u32) -> vec3<f32> {
  var o = vec3<f32>(0.5);
  o[axis] = 0.0;
  return o;
}

fn cell_center(c: vec3<i32>) -> vec3<f32> {
  return S.origin + S.h * (vec3<f32>(c) + vec3<f32>(0.5));
}

fn face_position(axis: u32, c: vec3<i32>) -> vec3<f32> {
  return S.origin + S.h * (vec3<f32>(c) + face_offset(axis));
}

fn velocity_at(u: texture_3d<f32>, v: texture_3d<f32>, w: texture_3d<f32>, x: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(sample_lattice(u, x, face_offset(0u)), sample_lattice(v, x, face_offset(1u)),
                   sample_lattice(w, x, face_offset(2u)));
}

// Smooth bump: 1 at the center, 0 at the radius and beyond.
fn falloff(x: vec3<f32>, centerRadius: vec4<f32>) -> f32 {
  let d = x - centerRadius.xyz;
  let r2 = dot(d, d) / (centerRadius.w * centerRadius.w);
  if (r2 >= 1.0) { return 0.0; }
  return (1.0 - r2) * (1.0 - r2);
}

// Face (axis, c) lies in the face lattice of that axis?
fn face_in_range(axis: u32, c: vec3<i32>) -> bool {
  var dims = vec3<i32>(i32(S.n));
  dims[axis] = i32(S.n) + 1;
  return all(c >= vec3<i32>(0)) && all(c < dims);
}

// Face on a wall of the box (normal velocity zero).
fn face_on_wall(axis: u32, c: vec3<i32>) -> bool {
  return c[axis] == 0 || c[axis] == i32(S.n);
}

// Solid obstacle at a cell: xyz wall velocity, w = 1 if the cell center lies inside a solid (else 0).
// Cells outside the box are never solid.
fn cell_solid(c: vec3<i32>) -> vec4<f32> {
  if (S.solidCount == 0u || any(c < vec3<i32>(0)) || any(c >= vec3<i32>(i32(S.n)))) { return vec4<f32>(0.0); }
  let p = cell_center(c);
  for (var i = 0u; i < S.solidCount; i++) {
    if (solid_distance(S.solids[i], p) < 0.0) { return vec4<f32>(S.solids[i].c.xyz, 1.0); }
  }
  return vec4<f32>(0.0);
}

// A face belongs to a solid if either cell it separates is solid. Its normal velocity is the wall velocity.
fn face_solid(axis: u32, c: vec3<i32>) -> vec4<f32> {
  var e = vec3<i32>(0);
  e[axis] = 1;
  let above = cell_solid(c);
  if (above.w > 0.0) { return above; }
  return cell_solid(c - e);
}
