//! Smooth noise for looks only. The simulation has its own, without floats.

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

fn hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1 << 24) as f32
}

fn ease(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Noise from 0 to 1 that repeats every `period` units.
fn value(p: Vec2, period: i32, seed: u32) -> f32 {
    let cell = p.floor();
    let t = Vec2::new(ease(p.x - cell.x), ease(p.y - cell.y));
    let at = |dx: i32, dy: i32| {
        let x = (cell.x as i32 + dx).rem_euclid(period);
        let y = (cell.y as i32 + dy).rem_euclid(period);
        hash(x, y, seed)
    };
    at(0, 0)
        .lerp(at(1, 0), t.x)
        .lerp(at(0, 1).lerp(at(1, 1), t.x), t.y)
}

fn repeating_fractal(p: Vec2, period: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut total, mut size) = (0.0, 0.0, 1.0);
    for octave in 0..octaves {
        let scale = 1 << octave;
        sum += size * value(p * scale as f32, period * scale, seed + octave);
        total += size;
        size *= 0.5;
    }
    sum / total
}

/// Layered noise from 0 to 1.
pub fn fractal(p: Vec2, octaves: u32, seed: u32) -> f32 {
    repeating_fractal(p, 1 << 16, octaves, seed)
}

/// Distance to the nearest of a set of scattered points: cracks and pebbles.
fn cells(p: Vec2, period: i32, seed: u32) -> f32 {
    let cell = p.floor();
    let mut nearest = [2.0_f32; 2];
    for dy in -1..=1 {
        for dx in -1..=1 {
            let c = cell + Vec2::new(dx as f32, dy as f32);
            let (x, y) = (
                (c.x as i32).rem_euclid(period),
                (c.y as i32).rem_euclid(period),
            );
            let distance = (c + Vec2::new(hash(x, y, seed), hash(x, y, seed + 1))).distance(p);
            if distance < nearest[0] {
                nearest = [distance, nearest[0]];
            } else {
                nearest[1] = nearest[1].min(distance);
            }
        }
    }
    (nearest[1] - nearest[0]).clamp(0.0, 1.0)
}

const SIZE: usize = 512;

/// A repeating texture of four noises: broad, fine, cracks and streaks.
pub fn texture() -> Image {
    let mut level: Vec<[f32; 4]> = Vec::with_capacity(SIZE * SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = Vec2::new(x as f32, y as f32) / SIZE as f32;
            level.push([
                repeating_fractal(p * 6.0, 6, 6, 11),
                repeating_fractal(p * 40.0, 40, 3, 23),
                cells(p * 12.0, 12, 37),
                repeating_fractal(p * Vec2::new(64.0, 16.0), 64, 2, 41),
            ]);
        }
    }
    with_mipmaps(
        level,
        SIZE,
        TextureFormat::Rgba8Unorm,
        ImageAddressMode::Repeat,
    )
}

/// Builds an image with every smaller size included, so it doesn't shimmer in
/// the distance.
pub fn with_mipmaps(
    mut level: Vec<[f32; 4]>,
    size: usize,
    format: TextureFormat,
    address: ImageAddressMode,
) -> Image {
    let bytes = |level: &[[f32; 4]]| -> Vec<u8> {
        level
            .iter()
            .flatten()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    };
    let extent = Extent3d {
        width: size as u32,
        height: size as u32,
        depth_or_array_layers: 1,
    };
    let mut data = bytes(&level);
    let mut image = Image::new(
        extent,
        TextureDimension::D2,
        data.clone(),
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    let (mut side, mut levels) = (size, 1);
    while side > 1 {
        let half = side / 2;
        level = (0..half * half)
            .map(|i| {
                let (x, y) = (i % half * 2, i / half * 2);
                std::array::from_fn(|channel| {
                    let at = |dx: usize, dy: usize| level[(y + dy) * side + x + dx][channel];
                    (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0
                })
            })
            .collect();
        data.extend(bytes(&level));
        side = half;
        levels += 1;
    }
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = levels;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address,
        address_mode_v: address,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 8,
        ..default()
    });
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeating_noise_has_no_seam() {
        for i in 0..50 {
            let y = i as f32 * 0.12;
            let (a, b) = (Vec2::new(0.0, y), Vec2::new(6.0, y));
            let difference = repeating_fractal(a, 6, 4, 1) - repeating_fractal(b, 6, 4, 1);
            assert!(difference.abs() < 0.001, "seam of {difference} at {y}");
        }
    }
}
