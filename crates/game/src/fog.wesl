// Darkens the ground that the player doesn't see, and whatever stands on it.
//
// The sheet is drawn over everything. Each pixel finds the ground behind it from the
// heights in the texture, so that hills don't shift the edge of what is in sight.
import bevy_pbr::render::{
    forward_io::VertexOutput,
    mesh_view_bindings::view,
};

const STEPS: f32 = 16.0;

struct Area {
    // Metres that the texture covers to the east and to the north.
    size: vec2<f32>,
    // Metres at the bottom of its heights, and from there to the top.
    low: f32,
    span: f32,
}

// Red: how dark. Green: height.
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var cells: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var cells_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var<uniform> area: Area;

fn look_up(at: vec3<f32>) -> vec4<f32> {
    let uv = vec2(at.x, -at.z) / area.size;
    return textureSampleLevel(cells, cells_sampler, uv, 0.0);
}

fn ground(at: vec3<f32>) -> f32 {
    return area.low + look_up(at).g * area.span;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let eye = view.world_position;
    let ray = normalize(in.world_position.xyz - eye);
    // Down from the highest ground until it is under the surface.
    let slope = ray / min(ray.y, -0.02);
    let top = min(area.low + area.span, eye.y);
    let step = slope * (top - area.low) / STEPS;
    var at = eye + slope * (top - eye.y);
    var above = at.y - ground(at);
    for (var i = 0.0; i < STEPS && above > 0.0; i += 1.0) {
        let next = at - step;
        let left = next.y - ground(next);
        if left <= 0.0 {
            at = mix(at, next, above / (above - left));
            break;
        }
        at = next;
        above = left;
    }
    return vec4(0.008, 0.012, 0.016, smoothstep(0.0, 1.0, look_up(at).r));
}
