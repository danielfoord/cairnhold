// Ground, crags and boulders. Materials are chosen by slope, height above the
// river and noise, never by grid cell, so the grid doesn't show.
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var noise_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var noise_sampler: sampler;

fn noise(p: vec2<f32>) -> vec4<f32> {
    return textureSample(noise_texture, noise_sampler, p);
}

// Rock is projected from three sides, so cliffs aren't stretched.
fn rock_noise(p: vec3<f32>, n: vec3<f32>, scale: f32) -> vec4<f32> {
    var w = pow(abs(n), vec3(4.0));
    w /= w.x + w.y + w.z;
    return noise(p.zy * scale) * w.x + noise(p.xz * scale) * w.y + noise(p.xy * scale) * w.z;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xyz;
    let n = normalize(in.world_normal);

    // Turned between sizes, so the repeats don't line up.
    let turned = vec2(p.x * 0.8 - p.z * 0.6, p.x * 0.6 + p.z * 0.8);
    let broad = noise(p.xz / 170.0);
    let mid = noise(turned / 37.0);
    let fine = noise(p.xz / 7.0);
    // Detail for close views. Smaller mipmaps fade it out with distance.
    let close = noise(turned / 1.3);
    let rock_large = rock_noise(p, n, 1.0 / 19.0);
    let rock_small = rock_noise(p, n, 1.0 / 5.0);

    let slope = 1.0 - n.y;
    let rock = smoothstep(0.20, 0.34, slope + (mid.r - 0.5) * 0.25 + (fine.g - 0.5) * 0.10);
    let above = p.y + (mid.r - 0.5) * 1.2 + (fine.g - 0.5) * 0.3;
    let shore = 1.0 - smoothstep(0.35, 1.15, above);
    let wet = 1.0 - smoothstep(-0.05, 0.4, p.y + (fine.r - 0.5) * 0.3);
    let bare = smoothstep(0.56, 0.68, broad.r * 0.45 + mid.r * 0.4 + fine.r * 0.15);

    var grass = mix(vec3(0.050, 0.085, 0.018), vec3(0.120, 0.150, 0.035), smoothstep(0.3, 0.7, broad.r));
    grass = mix(grass, vec3(0.185, 0.170, 0.060), smoothstep(0.48, 0.72, mid.r) * 0.65);
    grass *= 0.62 + 0.75 * fine.a * (0.6 + 0.8 * fine.g);
    grass *= 0.45 + 1.1 * close.a;

    let earth = mix(vec3(0.105, 0.068, 0.036), vec3(0.190, 0.135, 0.078), fine.r) * (0.75 + 0.5 * fine.g) * (0.55 + 0.9 * close.g);
    let pebbles = smoothstep(0.0, 0.45, noise(turned / 2.7).b) * (0.55 + 0.45 * mid.g);
    let gravel = mix(vec3(0.120, 0.098, 0.068), vec3(0.310, 0.270, 0.205), fine.g * 0.45 + fine.r * 0.3 + pebbles * 0.25);

    let layers = noise(vec2(p.y * 0.11 + rock_large.r * 0.25, 0.37)).r;
    var stone = mix(vec3(0.115, 0.108, 0.098), vec3(0.330, 0.310, 0.275), rock_small.r * 0.6 + layers * 0.5);
    stone *= 0.68 + 0.32 * smoothstep(0.0, 0.22, rock_large.b);
    // Moss settles on flatter parts of the stone.
    stone = mix(stone, vec3(0.070, 0.090, 0.025), smoothstep(0.80, 1.10, n.y + (rock_small.r - 0.5) * 0.7) * 0.6);

    var color = mix(grass, earth, bare * 0.7);
    color = mix(color, gravel, shore);
    color = mix(color, stone, rock);
    color *= mix(1.0, 0.42, wet);

    // Small bumps, from how the noise changes across the surface.
    let step = 0.12;
    let base = noise(p.xz / 7.0);
    let east = noise((p.xz + vec2(step, 0.0)) / 7.0);
    let south = noise((p.xz + vec2(0.0, step)) / 7.0);
    let soft = vec3(
        (east.r + east.g * 0.4) - (base.r + base.g * 0.4),
        0.0,
        (south.r + south.g * 0.4) - (base.r + base.g * 0.4),
    );
    let chips = vec3(
        rock_noise(p + vec3(step, 0.0, 0.0), n, 0.2).r,
        rock_noise(p + vec3(0.0, step, 0.0), n, 0.2).r,
        rock_noise(p + vec3(0.0, 0.0, step), n, 0.2).r,
    ) - rock_small.r;
    pbr_input.N = normalize(n - mix(soft * 0.9, chips * 1.8, rock) * (1.0 - wet * 0.6));

    pbr_input.material.base_color = vec4(color, 1.0);
    pbr_input.material.perceptual_roughness = mix(0.95, 0.38, wet);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
