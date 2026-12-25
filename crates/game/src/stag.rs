//! The Rootstag's figures, from a model file. `art/rootstag/derive.py` makes it
//! from the high-detail model.

use bevy::{
    gltf::{Gltf, GltfAssetLabel},
    prelude::*,
};

use crate::soldiers::{FRAMES, Figure, Gear};

const FILE: &str = "models/rootstag.glb";

/// How bright the fire inside burns, before and after better antlers.
const FIRE: [f32; 2] = [7.0, 18.0];

/// Where one level of detail is in the file, which keeps its meshes in order of
/// name. The standing mesh comes after those of the gallop.
struct Places {
    first_mesh: usize,
    fire: usize,
    color: usize,
    rough: usize,
    normal: Option<usize>,
}

const NEAR: Places = Places {
    first_mesh: FRAMES + 1,
    fire: 3,
    normal: Some(4),
    color: 5,
    rough: 6,
};
const FAR: Places = Places {
    first_mesh: 0,
    fire: 0,
    color: 1,
    rough: 2,
    normal: None,
};

pub fn file(assets: &AssetServer) -> Handle<Gltf> {
    assets.load(FILE)
}

/// Close by, then far away.
pub fn figures(
    assets: &AssetServer,
    materials: &mut Assets<StandardMaterial>,
    gear: Gear,
) -> [Figure; 2] {
    [NEAR, FAR].map(|places| {
        let mesh = |i: usize| {
            let (mesh, primitive) = (places.first_mesh + i, 0);
            assets.load(GltfAssetLabel::Primitive { mesh, primitive }.from_asset(FILE))
        };
        let texture = |i: usize| assets.load(GltfAssetLabel::Texture(i).from_asset(FILE));
        let fire = FIRE[usize::from(gear.weapon)];
        Figure {
            standing: mesh(FRAMES),
            walking: (0..FRAMES).map(mesh).collect(),
            material: materials.add(StandardMaterial {
                base_color_texture: Some(texture(places.color)),
                normal_map_texture: places.normal.map(texture),
                metallic_roughness_texture: Some(texture(places.rough)),
                perceptual_roughness: 1.0,
                emissive: LinearRgba::rgb(fire, fire, fire),
                emissive_texture: Some(texture(places.fire)),
                // Thin parts such as ribs show their insides.
                cull_mode: None,
                double_sided: true,
                ..default()
            }),
        }
    })
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    /// What the file says is in it.
    fn contents() -> Value {
        let path = format!("{}/assets/{FILE}", env!("CARGO_MANIFEST_DIR"));
        let bytes = std::fs::read(path).unwrap();
        let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&bytes[20..20 + length]).unwrap()
    }

    #[test]
    fn everything_is_where_the_game_looks() {
        let file = contents();
        for (places, letter, name) in [(NEAR, "N", "Near"), (FAR, "F", "Far")] {
            for i in 0..=FRAMES {
                let pose = if i == FRAMES {
                    "stand".into()
                } else {
                    i.to_string()
                };
                let mesh = &file["meshes"][places.first_mesh + i];
                assert_eq!(mesh["name"], format!("{letter}_{pose}"));
            }
            for (texture, kind) in [
                (Some(places.fire), "fire"),
                (Some(places.color), "color"),
                (Some(places.rough), "rough"),
                (places.normal, "normal"),
            ] {
                let Some(texture) = texture else { continue };
                let image = file["textures"][texture]["source"].as_u64().unwrap() as usize;
                let expected = format!("Rootstag{name}_{kind}");
                assert_eq!(file["images"][image]["name"], expected);
            }
        }
    }

    #[test]
    fn stands_on_the_ground() {
        let file = contents();
        for mesh in file["meshes"].as_array().unwrap() {
            let at = mesh["primitives"][0]["attributes"]["POSITION"].as_u64();
            let lowest = file["accessors"][at.unwrap() as usize]["min"][1]
                .as_f64()
                .unwrap();
            // All four hooves leave the ground for a moment in a gallop.
            let highest = if mesh["name"].as_str().unwrap().ends_with("stand") {
                0.08
            } else {
                0.25
            };
            assert!((-0.05..highest).contains(&lowest), "{mesh}: {lowest}");
        }
    }

    #[test]
    fn far_away_has_under_half_the_triangles() {
        let file = contents();
        let [near, far] = [NEAR, FAR].map(|places| {
            let mesh = &file["meshes"][places.first_mesh];
            let indices = mesh["primitives"][0]["indices"].as_u64().unwrap() as usize;
            file["accessors"][indices]["count"].as_u64().unwrap() / 3
        });
        assert!(far * 2 < near, "{far} of {near}");
        assert!(near < 7_000, "{near}");
    }
}
