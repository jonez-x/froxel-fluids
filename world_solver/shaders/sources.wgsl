// Adds smoke sources: density and temperature per second inside each source sphere.
@group(0) @binding(1) var densityIn: texture_3d<f32>;
@group(0) @binding(2) var temperatureIn: texture_3d<f32>;
@group(0) @binding(3) var densityOut: texture_storage_3d<r32float, write>;
@group(0) @binding(4) var temperatureOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= vec3<u32>(S.n))) { return; }
  let c = vec3<i32>(id);
  let x = cell_center(c);
  var d = ld(densityIn, c);
  var t = ld(temperatureIn, c);
  for (var s = 0u; s < S.sourceCount; s++) {
    let f = falloff(x, S.sources[s].centerRadius) * S.dt;
    d += S.sources[s].amount.x * f;
    t += S.sources[s].amount.y * f;
  }
  if (cell_solid(c).w > 0.0) { d = 0.0; t = 0.0; }  // sources do not emit inside a solid
  textureStore(densityOut, c, vec4<f32>(d, 0.0, 0.0, 0.0));
  textureStore(temperatureOut, c, vec4<f32>(t, 0.0, 0.0, 0.0));
}
