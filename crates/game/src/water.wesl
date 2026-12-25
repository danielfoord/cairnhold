// The river. The mesh's red vertex colour holds the depth in metres, over 4, when it
// is calm.
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::globals,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var noise_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var noise_sampler: sampler;
// How frozen, how broken the ice is, how muddy the flood is, and metres risen.
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> state: vec4<f32>;

fn noise(p: vec2<f32>) -> vec4<f32> {
    return textureSample(noise_texture, noise_sampler, p);
}

fn waves(p: vec2<f32>, time: f32) -> f32 {
    let a = noise(p / 23.0 + vec2(0.004, 0.030) * time).r;
    let b = noise(p.yx / 11.0 + vec2(0.055, -0.012) * time).r;
    let c = noise(p / 5.0 + vec2(-0.02, 0.11) * time).r;
    return a * 1.0 + b * 0.55 + c * 0.22;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xz;
    let time = globals.time;
    let depth = in.color.r * 4.0 + state.w;

    let step = 0.25;
    let here = waves(p, time);
    let tilt = vec2(waves(p + vec2(step, 0.0), time), waves(p + vec2(0.0, step), time)) - here;

    // Ice spreads in patches, and has cracks that open before it breaks.
    let patches = smoothstep(0.30, 0.70, noise(p / 19.0).r);
    let ice = smoothstep(0.0, 0.2, state.x * 1.2 - patches);
    let veins = min(abs(noise(p / 37.0).r - 0.5), abs(noise(p.yx / 23.0 + 0.3).r - 0.5) * 1.3);
    let crack = (1.0 - smoothstep(0.003, 0.010 + 0.022 * state.y, veins)) * (0.4 + 0.6 * state.y);

    let rough = mix(1.5, 0.08, ice);
    let n = normalize(vec3(-tilt.x * rough, 1.0, -tilt.y * rough));
    pbr_input.N = n;

    let shallow = vec3(0.085, 0.130, 0.095);
    let deep = vec3(0.010, 0.034, 0.040);
    var color = mix(shallow, deep, 1.0 - exp(-depth * 1.3));
    color = mix(color, vec3(0.105, 0.078, 0.042), state.z * 0.85);

    // Foam where the river drags over its bed: along the banks and at the fords.
    let drift = noise(p / 6.0 + vec2(0.01, 0.09) * time);
    let lace = noise(p / 13.0 + vec2(-0.01, 0.06) * time);
    // Its width varies, so banks don't get an even white outline.
    let reach = 0.10 + 0.55 * smoothstep(0.35, 0.70, noise(p / 31.0).r);
    let edge = 1.0 - smoothstep(0.0, reach, depth);
    let torn = max(edge, state.z * 0.55);
    let foam = smoothstep(0.52, 0.80, drift.r * 0.65 + (1.0 - lace.b) * 0.25 + edge * 0.12) * torn * 0.8 * (1.0 - ice);
    color = mix(color, vec3(0.62, 0.66, 0.64), foam);

    let facing = clamp(dot(n, pbr_input.V), 0.0, 1.0);
    let mirror = (0.03 + 0.97 * pow(1.0 - facing, 5.0)) * (1.0 - 0.6 * ice);

    let snow = smoothstep(0.44, 0.62, noise(p / 43.0 + 0.6).r * 0.7 + noise(p / 11.0).r * 0.3);
    let frozen = mix(vec3(0.26, 0.40, 0.47), vec3(0.70, 0.76, 0.80), snow);
    color = mix(color, mix(frozen, vec3(0.020, 0.055, 0.070), crack), ice);

    let clear = 1.0 - exp(-depth * 2.4);
    let water = max(max(clear * 0.88 + 0.10, max(foam, mirror)), state.z * 0.9);
    let alpha = smoothstep(0.0, 0.10, depth) * mix(water, 0.97, ice);
    pbr_input.material.base_color = vec4(color, alpha);
    pbr_input.material.perceptual_roughness = mix(mix(0.13, 0.85, foam), 0.5 + 0.35 * snow, ice);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    // Sky seen in the surface.
    out.color = vec4(out.color.rgb + in.color.g * vec3(0.55, 0.68, 0.80) * mirror * (1.0 - foam), alpha);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
