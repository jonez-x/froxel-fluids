// Bounded semi-Lagrangian MacCormack, Crane, Llamas & Tariq (GPU Gems 3, 30.2.3).
// Reverse the undamped predictor, estimate lost detail, and limit it to its original donor cells.
@group(0) @binding(1) var u: texture_3d<f32>;
@group(0) @binding(2) var v: texture_3d<f32>;
@group(0) @binding(3) var w: texture_3d<f32>;
@group(0) @binding(4) var densityIn: texture_3d<f32>;
@group(0) @binding(5) var temperatureIn: texture_3d<f32>;
@group(0) @binding(6) var predictedDensity: texture_3d<f32>;
@group(0) @binding(7) var predictedTemperature: texture_3d<f32>;
@group(0) @binding(8) var densityOut: texture_storage_3d<r32float, write>;
@group(0) @binding(9) var temperatureOut: texture_storage_3d<r32float, write>;

fn old_pair(c: vec3<i32>) -> vec2<f32> {
  return vec2<f32>(ld(densityIn, c), ld(temperatureIn, c));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= vec3<u32>(S.n))) { return; }
  let c = vec3<i32>(id);
  let x = cell_center(c);
  let delta = S.dt * velocity_at(u, v, w, x);
  let last = vec3<i32>(i32(S.n) - 1);
  let donor = (x - delta - S.origin) / S.h - vec3<f32>(0.5);
  let reverse = (x + delta - S.origin) / S.h - vec3<f32>(0.5);
  var q = vec2<f32>(ld(predictedDensity, c), ld(predictedTemperature, c));
  // A trace clipped by the closed box is irreversible. Keep the first-order prediction there.
  if (all(min(donor, reverse) >= vec3<f32>(0.0)) && all(max(donor, reverse) <= vec3<f32>(last))) {
    let back = vec2<f32>(sample_lattice(predictedDensity, x + delta, vec3<f32>(0.5)),
                         sample_lattice(predictedTemperature, x + delta, vec3<f32>(0.5)));
    let lo = vec3<i32>(floor(donor));
    var qMin = old_pair(lo);
    var qMax = qMin;
    for (var k = 1u; k < 8u; k++) {
      let corner = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
      let qOld = old_pair(min(lo + corner, last));
      qMin = min(qMin, qOld);
      qMax = max(qMax, qOld);
    }
    q = clamp(q + 0.5 * (old_pair(c) - back), qMin, qMax);
  }
  q *= tracer_keep(id.y);
  if (cell_solid(c).w > 0.0) { q = vec2<f32>(0.0); }  // no smoke inside a solid
  textureStore(densityOut, c, vec4<f32>(max(0.0, q.x), 0.0, 0.0, 0.0));
  textureStore(temperatureOut, c, vec4<f32>(q.y, 0.0, 0.0, 0.0));
}
