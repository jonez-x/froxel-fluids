struct RenderParams {
    camera: FroxelUniform,
    width: u32, height: u32, stepsPerSlice: u32, viewMode: u32,
    extinction: f32, maxDepth: f32, lightHeight: f32, sliceIndex: u32,
    hasWorld: u32, hasScene: u32, showFloor: u32, singleScattering: u32,
    worldOrigin: vec3<f32>, cellSize: f32,
    studioBackdrop: u32, densityRelief: u32, hasLightCache: u32, floorFilterHeight: f32,
    outletCenter: vec2<f32>, outletRadius: f32, outletPadding: f32,
    solidInfo: vec4<u32>,
    solids: array<Solid, 8>,
}

struct Surface { depth: f32, radiance: f32 }

@group(0) @binding(0) var<uniform> R: RenderParams;
@group(0) @binding(1) var density: texture_3d<f32>;
@group(0) @binding(2) var<storage, read_write> image: array<f32>;
@group(0) @binding(3) var worldDensity: texture_3d<f32>;
@group(0) @binding(4) var<storage, read> scene: array<Surface>;
@group(0) @binding(5) var lightOpticalDepth: texture_3d<f32>;

fn world_interval(origin: vec3<f32>, dir: vec3<f32>, start: f32, end: f32) -> vec2<f32> {
    let upper = R.worldOrigin + R.cellSize * vec3<f32>(textureDimensions(worldDensity));
    var enter = start;
    var leave = end;
    for (var axis = 0u; axis < 3u; axis++) {
        if (dir[axis] == 0.0) {
            if (origin[axis] < R.worldOrigin[axis] || origin[axis] > upper[axis]) { return vec2<f32>(0.0); }
        } else {
            let a = (R.worldOrigin[axis] - origin[axis]) / dir[axis];
            let b = (upper[axis] - origin[axis]) / dir[axis];
            enter = max(enter, min(a, b));
            leave = min(leave, max(a, b));
        }
    }
    return vec2<f32>(enter, leave);
}

fn world_sample(p: vec3<f32>) -> f32 {
    return trilinear(worldDensity, (p - R.worldOrigin) / R.cellSize);
}

fn ground_layer(lo: vec2<i32>, hi: vec2<i32>, k: i32,
                slopesY: vec4<f32>, weightsXY: vec4<f32>) -> vec2<f32> {
    let depth = froxel_slice_depth(R.camera, f32(k) + 0.5);
    let heights = vec4<f32>(R.camera.invView[3].y) + depth * slopesY;
    let w = select(vec4<f32>(0.0), weightsXY, heights >= vec4<f32>(0.0));
    let samples = vec4<f32>(textureLoad(density, vec3<i32>(lo, k), 0).x,
                            textureLoad(density, vec3<i32>(hi.x, lo.y, k), 0).x,
                            textureLoad(density, vec3<i32>(lo.x, hi.y, k), 0).x,
                            textureLoad(density, vec3<i32>(hi, k), 0).x);
    return vec2<f32>(dot(w, samples), dot(w, vec4<f32>(1.0)));
}

// Exclude samples below the floor but keep empty cells in the interpolation weight.
fn camera_density(uvw: vec3<f32>, height: f32) -> f32 {
    if (R.floorFilterHeight == 0.0 || height > R.floorFilterHeight) {
        return trilinear(density, uvw);
    }
    let cam = R.camera;
    let last = vec3<i32>(textureDimensions(density)) - vec3<i32>(1);
    let q = clamp(uvw - vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(last));
    let lo = vec3<i32>(floor(q));
    let hi = min(lo + vec3<i32>(1), last);
    let frac = q - vec3<f32>(lo);
    let dims = vec2<f32>(f32(cam.nx), f32(cam.ny));
    let tangent = cam.tanHalfFovY * vec2<f32>(cam.aspect, 1.0);
    let up = vec2<f32>(cam.invView[0].y, cam.invView[1].y);
    let slopeLo = ((vec2<f32>(lo.xy) + vec2<f32>(0.5)) * 2.0 / dims - vec2<f32>(1.0)) * tangent * up;
    let slopeHi = ((vec2<f32>(hi.xy) + vec2<f32>(0.5)) * 2.0 / dims - vec2<f32>(1.0)) * tangent * up;
    let slopesY = vec4<f32>(slopeLo.x, slopeHi.x, slopeLo.x, slopeHi.x) +
                  vec4<f32>(slopeLo.y, slopeLo.y, slopeHi.y, slopeHi.y) - vec4<f32>(cam.invView[2].y);
    let wx = vec2<f32>(1.0 - frac.x, frac.x);
    let wy = vec2<f32>(1.0 - frac.y, frac.y);
    let weightsXY = wx.xyxy * wy.xxyy;
    let pair = mix(ground_layer(lo.xy, hi.xy, lo.z, slopesY, weightsXY),
                   ground_layer(lo.xy, hi.xy, hi.z, slopesY, weightsXY), frac.z);
    if (pair.y == 0.0) { return 0.0; }
    return max(pair.x / pair.y, 0.0);
}

fn light_transmittance(p: vec3<f32>, floorRay: bool) -> f32 {
    if (R.hasLightCache != 0u) {
        let dims = vec3<f32>(textureDimensions(worldDensity));
        let local = (p - R.worldOrigin) / R.cellSize;
        let span = light_base_range(dims);
        let uv = (local.xz - lightSlope * local.y - span.xy) / (span.zw - span.xy);
        if (local.y >= dims.y || any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) { return 1.0; }
        let unit = vec3<f32>(uv.x, max(local.y, 0.0) / dims.y, uv.y);
        let texel = vec3<f32>(0.5) + unit * vec3<f32>(textureDimensions(lightOpticalDepth) - vec3<u32>(1u));
        return exp(-R.extinction * trilinear(lightOpticalDepth, texel));
    }
    let sun = normalize(lightRay);
    let box = world_interval(p, sun, 0.0, 1e30);
    if (box.y <= box.x) { return 1.0; }
    var count = 8u;
    if (floorRay) {
        count = u32(clamp(ceil((box.y - box.x) / R.cellSize), 8.0, 48.0));
    }
    var tau = 0.0;
    var a = box.x;
    for (var i = 1u; i <= count; i++) {
        var u = f32(i) / f32(count);
        if (R.studioBackdrop != 0u && !floorRay) { u *= u; }
        let b = mix(box.x, box.y, u);
        tau += world_sample(p + sun * (0.5 * (a + b))) * (b - a);
        a = b;
    }
    return exp(-R.extinction * tau);
}

fn source_light(p: vec3<f32>, rho: f32) -> f32 {
    if (R.singleScattering == 0u) {
        return 0.75 + 0.25 * clamp(p.y / R.lightHeight, 0.0, 1.0);
    }
    let incident = 0.16 + 0.84 * light_transmittance(p, false);
    if (R.densityRelief == 0u) { return incident; }

    let delta = normalize(lightRay) * (2.0 * R.cellSize);
    let ahead = world_to_froxel(R.camera, p + delta);
    var backFraction = 1.0;
    if (R.floorFilterHeight > 0.0) { backFraction = clamp(p.y / delta.y, 0.0, 1.0); }
    let backPoint = p - delta * backFraction;
    let behind = world_to_froxel(R.camera, backPoint);
    if (!ahead.inside || !behind.inside) { return incident; }
    let frontDensity = camera_density(ahead.uvw, p.y + delta.y);
    let backDensity = camera_density(behind.uvw, backPoint.y);
    let gradient = (backDensity - frontDensity) * (2.0 / (1.0 + backFraction)) /
                   (0.18 + frontDensity + backDensity + rho);
    return incident * (1.0 + 0.85 * clamp(2.5 * gradient, -0.85, 0.75));
}

fn studio_floor(pos: vec3<f32>) -> f32 {
    var center = vec2<f32>(0.0);
    if (R.hasWorld != 0u) {
        center = R.worldOrigin.xz + 0.5 * R.cellSize * vec2<f32>(textureDimensions(worldDensity).xz);
    }
    let offset = pos.xz - center;
    let pool = exp(-0.028 * dot(offset, offset));
    var light = 1.0;
    if (R.singleScattering != 0u && pool > 0.01 && R.viewMode == 0u) {
        light = light_transmittance(pos, true);
    }
    let surface = 0.026 + pool * (0.064 + 0.040 * light);
    if (R.outletRadius <= 0.0) { return surface; }
    let radius = distance(pos.xz, R.outletCenter) / R.outletRadius;
    let disc = 1.0 - smoothstep(0.98, 1.03, radius);
    let rim = smoothstep(0.82, 0.91, radius);
    return mix(surface, surface * mix(0.32, 1.18, rim), disc);
}

struct Medium { radiance: f32, transmittance: f32 }

fn accumulate(m: Medium, rho: f32, ds: f32, pos: vec3<f32>) -> Medium {
    if (rho <= 0.0 || R.extinction == 0.0) { return m; }
    let attenuation = exp(-R.extinction * rho * ds);
    var light = m.radiance;
    if (R.viewMode == 0u) { light += m.transmittance * (1.0 - attenuation) * source_light(pos, rho); }
    return Medium(light, m.transmittance * attenuation);
}

fn march_world(m: Medium, eye: vec3<f32>, dir: vec3<f32>, dirLen: f32, start: f32, end: f32) -> Medium {
    if (R.hasWorld == 0u || end <= start || m.transmittance <= 0.005) { return m; }
    let box = world_interval(eye, dir, start, end);
    if (box.y <= box.x) { return m; }
    let count = max(1u, u32(ceil((box.y - box.x) * dirLen / R.cellSize)));
    let step = (box.y - box.x) / f32(count);
    var result = m;
    for (var i = 0u; i < count && result.transmittance > 0.005; i++) {
        let pos = eye + (box.x + (f32(i) + 0.5) * step) * dir;
        result = accumulate(result, world_sample(pos), step * dirLen, pos);
    }
    return result;
}

fn solids_nearest(p: vec3<f32>) -> vec2<f32> {
  var best = vec2<f32>(1e30, 0.0);
  for (var i = 0u; i < R.solidInfo.x; i++) {
    let d = solid_distance(R.solids[i], p);
    if (d < best.x) { best = vec2<f32>(d, f32(i)); }
  }
  return best;
}

fn solid_radiance(p: vec3<f32>, d: vec3<f32>, shape: u32) -> f32 {
  let e = 0.004;
  let n = normalize(vec3<f32>(
    solids_nearest(p + vec3<f32>(e, 0.0, 0.0)).x - solids_nearest(p - vec3<f32>(e, 0.0, 0.0)).x,
    solids_nearest(p + vec3<f32>(0.0, e, 0.0)).x - solids_nearest(p - vec3<f32>(0.0, e, 0.0)).x,
    solids_nearest(p + vec3<f32>(0.0, 0.0, e)).x - solids_nearest(p - vec3<f32>(0.0, 0.0, e)).x));
  let sun = normalize(vec3<f32>(0.45, 0.8, 0.35));
  let albedo = R.solids[shape].c.w;
  let diffuse = max(dot(n, sun), 0.0);
  let sky = 0.5 + 0.5 * n.y;
  let fresnel = pow(1.0 - max(dot(n, -d), 0.0), 3.0);
  let glint = pow(max(dot(reflect(d, n), sun), 0.0), 40.0);
  let radiance = albedo * (0.07 + 0.22 * sky + 0.75 * diffuse) + (0.30 * fresnel * sky + 0.55 * glint) * (0.35 + albedo);
  return clamp(radiance, 0.0, 1.0);
}

fn trace_solids(eye: vec3<f32>, dir: vec3<f32>, dirLen: f32, maxDepth: f32) -> Surface {
  let d = dir / dirLen;
  let limit = maxDepth * dirLen;
  var s = 0.0;
  for (var i = 0; i < 160; i++) {
    let p = eye + s * d;
    let near = solids_nearest(p);
    if (near.x < 0.0015 + 0.0004 * s) {
      return Surface(s / dirLen, solid_radiance(p, d, u32(near.y)));
    }
    s += max(near.x, 0.002);
    if (s > limit) { break; }
  }
  return Surface(1e30, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= R.width || id.y >= R.height) { return; }
    let pixel = id.x + R.width * id.y;
    let cam = R.camera;
    let uvImage = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(R.width), f32(R.height));
    let ndc = vec2<f32>(2.0 * uvImage.x - 1.0, 1.0 - 2.0 * uvImage.y);
    let uv = (ndc * 0.5 + vec2<f32>(0.5)) * vec2<f32>(f32(cam.nx), f32(cam.ny));
    if (R.viewMode == 2u) {
        let rho = trilinear(density, vec3<f32>(uv, f32(R.sliceIndex) + 0.5));
        image[pixel] = 1.0 - exp(-rho);
        return;
    }
    let dirView = vec3<f32>(ndc.x * cam.tanHalfFovY * cam.aspect, ndc.y * cam.tanHalfFovY, -1.0);
    let dir = (cam.invView * vec4<f32>(dirView, 0.0)).xyz;
    let eye = cam.invView[3].xyz;
    let dirLen = length(dirView);
    var surface = Surface(1e30, 0.10 + 0.08 * (1.0 - uvImage.y));
    if (R.studioBackdrop != 0u) {
        surface.radiance = mix(0.026, 0.008, smoothstep(0.0, 0.58, dir.y / dirLen));
    }
    if (R.hasScene != 0u) {
        surface = scene[pixel];
        surface.depth = max(0.0, surface.depth);
    }
    if (R.solidInfo.x > 0u) {
        let hit = trace_solids(eye, dir, dirLen, min(surface.depth, R.maxDepth));
        if (hit.depth < surface.depth) { surface = hit; }
    }
    if (R.showFloor != 0u && dir.y < -1e-6 && eye.y >= 0.0) {
        let floorDepth = -eye.y / dir.y;
        if (floorDepth < surface.depth) {
            let floorPoint = eye + floorDepth * dir;
            if (R.studioBackdrop != 0u) {
                surface.radiance = studio_floor(floorPoint);
            } else {
                let tile = floor(floorPoint.xz);
                let parity = (i32(tile.x) + i32(tile.y)) & 1;
                surface.radiance = 0.18 + 0.11 * f32(parity) / (1.0 + 0.035 * floorDepth);
            }
            surface.depth = floorDepth;
        }
    }

    let end = min(surface.depth, R.maxDepth);
    var m = march_world(Medium(0.0, 1.0), eye, dir, dirLen, 0.0, min(cam.zNear, end));
    let sps = f32(R.stepsPerSlice);
    for (var s = 0u; s < cam.nz * R.stepsPerSlice && m.transmittance > 0.005; s++) {
        let slice = f32(s) / sps;
        let a = froxel_slice_depth(cam, slice);
        if (a >= end) { break; }
        let uncut = froxel_slice_depth(cam, f32(s + 1u) / sps);
        let b = min(uncut, end);
        var sampleSlice = (f32(s) + 0.5) / sps;
        if (b < uncut) {
            let endSlice = f32(cam.nz) * log(b / cam.zNear) / log(cam.zFar / cam.zNear);
            sampleSlice = 0.5 * (slice + endSlice);
        }
        let pos = eye + (0.5 * (a + b)) * dir;
        m = accumulate(m, camera_density(vec3<f32>(uv, sampleSlice), pos.y), (b - a) * dirLen, pos);
    }
    m = march_world(m, eye, dir, dirLen, cam.zFar, end);
    if (R.viewMode == 1u) {
        image[pixel] = 1.0 - m.transmittance;
    } else {
        image[pixel] = clamp(m.radiance + m.transmittance * surface.radiance, 0.0, 1.0);
    }
}
