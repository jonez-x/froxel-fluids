// Semi-Lagrangian advection of density and temperature (cell-centered) with dissipation.
@group(0) @binding(1) var u: texture_3d<f32>;
@group(0) @binding(2) var v: texture_3d<f32>;
@group(0) @binding(3) var w: texture_3d<f32>;
@group(0) @binding(4) var densityIn: texture_3d<f32>;
@group(0) @binding(5) var temperatureIn: texture_3d<f32>;
@group(0) @binding(6) var densityOut: texture_storage_3d<r32float, write>;
@group(0) @binding(7) var temperatureOut: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= vec3<u32>(S.n))) { return; }
  let c = vec3<i32>(id);
  let x = cell_center(c);
  let xb = x - S.dt * velocity_at(u, v, w, x);
  var d = sample_lattice(densityIn, xb, vec3<f32>(0.5));
  var t = sample_lattice(temperatureIn, xb, vec3<f32>(0.5));
  if (S.macCormackScalars == 0u) {
    let keep = tracer_keep(id.y);
    d = max(d * keep.x, 0.0);
    t *= keep.y;
  }
  if (cell_solid(c).w > 0.0) { d = 0.0; t = 0.0; }  // no smoke inside a solid
  textureStore(densityOut, c, vec4<f32>(d, 0.0, 0.0, 0.0));
  textureStore(temperatureOut, c, vec4<f32>(t, 0.0, 0.0, 0.0));
}
