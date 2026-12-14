struct TransportUniform {
    history: HistoryUniform,
    dt: f32,
    decay: f32,
    sourceScale: f32,
    flags: u32,
}

const HAS_DENSITY: u32 = 1u;
const HAS_DETAIL: u32 = 2u;
const SAMPLEABLE: u32 = 2u;

@group(0) @binding(0) var<uniform> transport: TransportUniform;
@group(0) @binding(1) var previousDetail: texture_3d<f32>;
@group(0) @binding(2) var velocityX: texture_3d<f32>;
@group(0) @binding(3) var velocityY: texture_3d<f32>;
@group(0) @binding(4) var velocityZ: texture_3d<f32>;
@group(0) @binding(5) var worldDensity: texture_3d<f32>;
@group(0) @binding(6) var<storage, read> detailVelocity: array<vec4<f32>>;
@group(0) @binding(7) var outputDetail: texture_storage_3d<r32float, write>;

fn load(volume: texture_3d<f32>, cell: vec3<u32>) -> f32 {
    return textureLoad(volume, vec3<i32>(cell), 0).x;
}

fn trilinear(volume: texture_3d<f32>, s: HistoryStencil) -> f32 {
    let w = s.weights;

    let bottomFront = mix(load(volume, vec3<u32>(s.lo.x, s.lo.y, s.lo.z)),
                          load(volume, vec3<u32>(s.hi.x, s.lo.y, s.lo.z)), w.x);
    let topFront = mix(load(volume, vec3<u32>(s.lo.x, s.hi.y, s.lo.z)),
                       load(volume, vec3<u32>(s.hi.x, s.hi.y, s.lo.z)), w.x);
    let bottomBack = mix(load(volume, vec3<u32>(s.lo.x, s.lo.y, s.hi.z)),
                         load(volume, vec3<u32>(s.hi.x, s.lo.y, s.hi.z)), w.x);
    let topBack = mix(load(volume, vec3<u32>(s.lo.x, s.hi.y, s.hi.z)),
                      load(volume, vec3<u32>(s.hi.x, s.hi.y, s.hi.z)), w.x);

    let front = mix(bottomFront, topFront, w.y);
    let back = mix(bottomBack, topBack, w.y);

    return mix(front, back, w.z);
}

fn world_density_at(position: vec3<f32>, fallback: f32) -> f32 {
    let grid = transport.history.current;
    let coord = world_to_froxel(grid, position);
    if (!coord.inside) {
        return fallback;
    }

    let first = vec3<f32>(0.5);
    let last = vec3<f32>(f32(grid.nx), f32(grid.ny), f32(grid.nz)) - vec3<f32>(0.5);
    let uvw = clamp(coord.uvw, first, last);

    return trilinear(worldDensity, history_stencil(grid, uvw));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= textureDimensions(outputDetail))) {
        return;
    }

    let grid = transport.history.current;
    let index = id.x + grid.nx * (id.y + grid.ny * id.z);
    let hasDensity = (transport.flags & HAS_DENSITY) != 0u;
    let hasDetail = (transport.flags & HAS_DETAIL) != 0u;

    let position = froxel_center(grid, id);
    let worldVelocity = vec3<f32>(load(velocityX, id), load(velocityY, id), load(velocityZ, id));

    var detailVel = vec3<f32>(0.0);
    if (hasDetail) {
        detailVel = detailVelocity[index].xyz;
    }

    let backtraced = position - transport.dt * (worldVelocity + detailVel);

    var old: HistoryCoord;
    if (all(backtraced == position)) {
        old = reproject_froxel(transport.history, vec3<f32>(id) + vec3<f32>(0.5));
    } else {
        old = world_to_previous_froxel(transport.history, backtraced);
    }

    var detail = 0.0;
    if ((old.flags & SAMPLEABLE) != 0u) {
        let stencil = history_stencil(transport.history.previous, old.previousUVW);
        detail = trilinear(previousDetail, stencil) * transport.decay;
    }

    if (hasDensity) {
        let density = load(worldDensity, id);

        if (hasDetail && transport.sourceScale != 0.0) {
            let displaced = position - transport.dt * detailVel;
            let displacedDensity = world_density_at(displaced, density);
            detail += transport.sourceScale * (displacedDensity - density);
        }

        detail = max(detail, -density);
    }

    textureStore(outputDetail, vec3<i32>(id), vec4<f32>(detail, 0.0, 0.0, 0.0));
}
