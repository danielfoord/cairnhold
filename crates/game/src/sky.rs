//! Light from the sky and the ground around, and what shiny things reflect. The sky
//! itself is never in view.

use std::f32::consts::{PI, TAU};

use bevy::{
    asset::RenderAssetUsages,
    camera::Exposure,
    image::Image,
    light::EnvironmentMapLight,
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};

use crate::{HAZE, SUN};

/// The brightest that the pictures can hold, in candelas per square metre.
const BRIGHTEST: f32 = 2_000.0;
/// Pixels along a side of the sharpest reflection. Each level after it has half as many,
/// and is for rougher surfaces.
const SIZE: u32 = 64;
const LEVELS: u32 = SIZE.ilog2() + 1;
/// Directions to look in for one blurred pixel.
const SAMPLES: u32 = 128;

/// In candelas per square metre.
const ZENITH: Vec3 = Vec3::new(165.0, 235.0, 440.0);
const GRASS: Vec3 = Vec3::new(170.0, 190.0, 80.0);
const GLOW: Vec3 = Vec3::new(450.0, 320.0, 180.0);

/// The same light from everywhere, for when there are no reflections: it's faster.
pub const EVEN_LIGHT: GlobalAmbientLight = GlobalAmbientLight {
    color: Color::srgb(0.62, 0.76, 1.0),
    brightness: 620.0,
    affects_lightmapped_meshes: true,
};

/// For the camera, when there are reflections.
#[derive(Resource)]
pub struct Sky(pub EnvironmentMapLight);

impl FromWorld for Sky {
    fn from_world(world: &mut World) -> Self {
        Self(light(&mut world.resource_mut::<Assets<Image>>()))
    }
}

fn light(images: &mut Assets<Image>) -> EnvironmentMapLight {
    EnvironmentMapLight {
        diffuse_map: images.add(cube(8, 1, |way, _| shine(way))),
        specular_map: images.add(cube(SIZE, LEVELS, |way, level| {
            reflection(way, level as f32 / (LEVELS - 1) as f32)
        })),
        intensity: BRIGHTEST,
        ..default()
    }
}

/// How bright it is in a direction.
fn radiance(way: Vec3) -> Vec3 {
    let haze =
        Vec3::from_array(HAZE.to_linear().to_f32_array_no_alpha()) / Exposure::default().exposure();
    let sky = haze.lerp(ZENITH, way.y.max(0.0).powf(0.45));
    let sky = sky + GLOW * way.dot(SUN.normalize()).max(0.0).powi(6);
    // Far hills blur the horizon.
    sky.lerp(GRASS, smooth((0.06 - way.y) / 0.14))
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Light on a matt surface that faces this way.
fn shine(normal: Vec3) -> Vec3 {
    average(normal, |u| (1.0 - u).sqrt(), |_| 1.0)
}

/// What a surface of this roughness shows of this direction.
fn reflection(way: Vec3, roughness: f32) -> Vec3 {
    if roughness == 0.0 {
        return radiance(way);
    }
    // The GGX spread of tiny facets. Each reflects from twice its own angle.
    let a2 = roughness.powi(4);
    let facet = |u: f32| ((1.0 - u) / (1.0 + (a2 - 1.0) * u)).sqrt();
    let cosine = |u| 2.0 * facet(u) * facet(u) - 1.0;
    average(way, cosine, |cosine| cosine.max(0.0))
}

/// The average around an axis. `cosine` turns an even spread from 0 to 1 into cosines
/// of the angle from the axis.
fn average(axis: Vec3, cosine: impl Fn(f32) -> f32, weight: impl Fn(f32) -> f32) -> Vec3 {
    let (side, up) = axis.any_orthonormal_pair();
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    let (mut sum, mut total) = (Vec3::ZERO, 0.0);
    for i in 0..SAMPLES {
        let cosine = cosine((i as f32 + 0.5) / SAMPLES as f32);
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        let (y, x) = (i as f32 * golden % TAU).sin_cos();
        let weight = weight(cosine);
        sum += weight * radiance(axis * cosine + (side * x + up * y) * sine);
        total += weight;
    }
    sum / total
}

/// Six square pictures of every direction, and smaller ones for each further level.
fn cube(size: u32, levels: u32, look: impl Fn(Vec3, u32) -> Vec3) -> Image {
    let mut data = Vec::new();
    for face in 0..6 {
        for level in 0..levels {
            let size = size >> level;
            for (y, x) in (0..size).flat_map(|y| (0..size).map(move |x| (y, x))) {
                let at = |i: u32| (i as f32 + 0.5) / size as f32 * 2.0 - 1.0;
                let light = look(direction(face, at(x), at(y)), level) / BRIGHTEST;
                let color = Color::linear_rgb(light.x, light.y, light.z);
                data.extend(color.to_srgba().to_u8_array());
            }
        }
    }
    let mut image = Image::new_uninit(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = levels;
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    image
}

/// Where a point of a face is, from the middle of the cube. Both go from -1 to 1, right
/// and down. Cube maps are left-handed, so Z is the other way round from the world's.
fn direction(face: u32, x: f32, y: f32) -> Vec3 {
    let way = match face {
        0 => Vec3::new(1.0, -y, -x),
        1 => Vec3::new(-1.0, -y, x),
        2 => Vec3::new(x, 1.0, y),
        3 => Vec3::new(x, -1.0, -y),
        4 => Vec3::new(x, -y, 1.0),
        _ => Vec3::new(-x, -y, -1.0),
    };
    (way * Vec3::new(1.0, 1.0, -1.0)).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brightness(light: Vec3) -> f32 {
        light.dot(Vec3::new(0.2126, 0.7152, 0.0722))
    }

    #[test]
    fn faces_look_along_their_axes() {
        // In the order that graphics cards use, with the world's Z turned round.
        let axes = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::NEG_Z,
            Vec3::Z,
        ];
        for (face, axis) in (0..).zip(axes) {
            assert!(direction(face, 0.0, 0.0).distance(axis) < 1e-6);
        }
        // Up is up on the four sides.
        for face in [0, 1, 4, 5] {
            assert!(direction(face, 0.0, -0.9).y > 0.5);
        }
    }

    #[test]
    fn neighbouring_faces_meet() {
        // The right edge of the face towards +Z is the left edge of the one towards +X.
        for y in [-0.7, 0.0, 0.7] {
            assert!(direction(4, 1.0, y).distance(direction(0, -1.0, y)) < 1e-6);
            assert!(direction(4, y, -1.0).distance(direction(2, y, 1.0)) < 1e-6);
        }
    }

    #[test]
    fn nothing_is_too_bright_for_the_pictures() {
        for face in 0..6 {
            for i in 0..400 {
                let at = |i: i32| i as f32 / 10.0 - 0.95;
                let light = radiance(direction(face, at(i % 20), at(i / 20)));
                assert!(light.max_element() < BRIGHTEST, "{light}");
                assert!(light.min_element() > 0.0, "{light}");
            }
        }
    }

    #[test]
    fn light_comes_from_above_and_from_the_suns_side() {
        let sunny = Vec3::new(SUN.x, 0.0, SUN.z).normalize();
        assert!(brightness(shine(Vec3::Y)) > 1.5 * brightness(shine(Vec3::NEG_Y)));
        assert!(brightness(shine(sunny)) > 1.2 * brightness(shine(-sunny)));
    }

    #[test]
    fn open_ground_is_as_bright_without_reflections() {
        let even = EVEN_LIGHT.color.to_linear().to_f32_array_no_alpha();
        let even = brightness(Vec3::from_array(even) * EVEN_LIGHT.brightness);
        let sky = brightness(shine(Vec3::Y));
        assert!((sky / even - 1.0).abs() < 0.08, "{sky} and {even}");
    }

    #[test]
    fn rough_surfaces_blur_the_sky() {
        let contrast = |roughness| {
            let at = |y| brightness(reflection(Vec3::new(1.0, y, 0.0).normalize(), roughness));
            at(0.3) - at(-0.3)
        };
        assert!(contrast(0.0) > contrast(0.4));
        assert!(contrast(0.4) > contrast(1.0));
        assert!(contrast(1.0) > 0.0);
    }

    #[test]
    fn pictures_have_every_level() {
        let image = cube(SIZE, LEVELS, |_, _| Vec3::ONE);
        let pixels: u32 = (0..LEVELS).map(|level| (SIZE >> level).pow(2)).sum();
        assert_eq!(SIZE >> (LEVELS - 1), 1);
        assert_eq!(image.data.unwrap().len() as u32, pixels * 6 * 4);
    }
}
