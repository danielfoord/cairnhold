//! Smaller sizes of textures. From far away, a pixel covers many texels: reading only a few
//! of them makes fine patterns look like grains, which flicker when something moves.

use std::sync::LazyLock;

use bevy::{prelude::*, render::render_resource::TextureFormat};

/// How bright each value of an sRGB colour is, from 0 to `u16::MAX`.
static BRIGHTNESS: LazyLock<Vec<u32>> = LazyLock::new(|| {
    let brightness = |value: u32| Srgba::gamma_function(value as f32 / 255.0) * 65535.0;
    (0..=255)
        .map(|value| brightness(value).round() as u32)
        .collect()
});

/// The value of each brightness.
static VALUES: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let value = |bright: u32| Srgba::gamma_function_inverse(bright as f32 / 65535.0) * 255.0;
    (0..=65535)
        .map(|bright| value(bright).round() as u8)
        .collect()
});

/// Adds sizes to an image with four bytes for each pixel, each half as wide as the one
/// before, for as long as the shorter side has at least `smallest` pixels.
pub fn add(image: &mut Image, smallest: u32) {
    let is_srgb = match image.texture_descriptor.format {
        TextureFormat::Rgba8UnormSrgb => true,
        TextureFormat::Rgba8Unorm => false,
        other => {
            warn!("can't make smaller sizes of a texture with the format {other:?}");
            return;
        }
    };
    let Some(data) = &mut image.data else { return };
    let size = image.texture_descriptor.size;
    let (mut wide, mut high) = (size.width as usize, size.height as usize);
    let (mut start, mut levels) = (0, 1);
    while wide.min(high) / 2 >= smallest.max(1) as usize {
        let end = data.len();
        for y in 0..high / 2 {
            for x in 0..wide / 2 {
                let first = start + (2 * y * wide + 2 * x) * 4;
                let four = [first, first + 4, first + wide * 4, first + wide * 4 + 4];
                let pixel: [u8; 4] = std::array::from_fn(|channel| {
                    let values = four.map(|at| usize::from(data[at + channel]));
                    // How see-through it is isn't a colour.
                    if is_srgb && channel < 3 {
                        let bright: u32 = values.iter().map(|&value| BRIGHTNESS[value]).sum();
                        VALUES[(bright as usize + 2) / 4]
                    } else {
                        ((values.iter().sum::<usize>() + 2) / 4) as u8
                    }
                });
                data.extend(pixel);
            }
        }
        (start, wide, high) = (end, wide / 2, high / 2);
        levels += 1;
    }
    image.texture_descriptor.mip_level_count = levels;
}

#[cfg(test)]
mod tests {
    use bevy::{
        asset::RenderAssetUsages,
        render::render_resource::{Extent3d, TextureDimension},
    };

    use super::*;

    fn image(width: u32, height: u32, format: TextureFormat, data: Vec<u8>) -> Image {
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let usage = RenderAssetUsages::RENDER_WORLD;
        Image::new(size, TextureDimension::D2, data, format, usage)
    }

    #[test]
    fn each_size_is_half_the_one_before() {
        let data = vec![90; 16 * 8 * 4];
        let mut whole = image(16, 8, TextureFormat::Rgba8UnormSrgb, data.clone());
        add(&mut whole, 1);
        assert_eq!(whole.texture_descriptor.mip_level_count, 4);
        let pixels = 16 * 8 + 8 * 4 + 4 * 2 + 2;
        assert_eq!(whole.data, Some(vec![90; pixels * 4]), "one colour stays");

        let mut some = image(16, 8, TextureFormat::Rgba8Unorm, data);
        add(&mut some, 4);
        assert_eq!(some.texture_descriptor.mip_level_count, 2);
        assert_eq!(some.data.unwrap().len(), (16 * 8 + 8 * 4) * 4);
    }

    #[test]
    fn a_smaller_pixel_is_as_bright_as_the_four_it_stands_for() {
        // Two black and two white pixels side by side, then four of another kind.
        let row = [[0, 0, 0, 0], [255; 4], [10, 20, 30, 40], [30, 40, 50, 60]];
        let data = [row, row].concat().concat();
        let smaller = |format| {
            let mut image = image(4, 2, format, data.clone());
            add(&mut image, 1);
            image.data.unwrap()[4 * 2 * 4..].to_vec()
        };
        // Half the light of white is 188 in sRGB.
        let color = smaller(TextureFormat::Rgba8UnormSrgb);
        assert_eq!(color[..4], [188, 188, 188, 128]);
        // Numbers that aren't colours are averaged as they are.
        let plain = smaller(TextureFormat::Rgba8Unorm);
        assert_eq!(plain, [128, 128, 128, 128, 20, 30, 40, 50]);
    }
}
