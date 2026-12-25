//! Trees, grass and boulders. They only decorate: the simulation knows forests
//! and crags as ground that soldiers can't cross.

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    image::ImageAddressMode,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::TextureFormat,
};
use cairnhold_sim::{CELL_SIZE, Cell, Ground, Map, Rng};

use crate::{
    Match, noise,
    terrain::{GroundMaterialHandle, SURROUNDINGS, drawn_height},
};

pub struct SceneryPlugin;

impl Plugin for SceneryPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, (spawn_trees, spawn_grass, spawn_boulders));
    }
}

/// Random numbers for looks, apart from the simulation's.
struct Dice(Rng);

impl Dice {
    fn new(seed: u64) -> Self {
        Self(Rng::new(seed))
    }

    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.0.below(1 << 20) as f32 / (1 << 20) as f32
    }

    fn direction(&mut self) -> Vec3 {
        let (angle, y) = (self.between(0.0, TAU), self.between(-1.0, 1.0));
        let flat = (1.0 - y * y).sqrt();
        Vec3::new(angle.cos() * flat, y, angle.sin() * flat)
    }
}

#[derive(Default)]
struct Builder {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Builder {
    fn vertex(&mut self, position: Vec3, normal: Vec3, uv: [f32; 2], color: Vec3) -> u32 {
        self.positions.push(position);
        self.normals.push(normal.normalize_or(Vec3::Y));
        self.uvs.push(uv);
        self.colors.push([color.x, color.y, color.z, 1.0]);
        self.positions.len() as u32 - 1
    }

    /// A flat square of leaves. `normal` is for lighting, not the way it faces.
    fn leaves(&mut self, center: Vec3, right: Vec3, up: Vec3, normal: Vec3, color: Vec3) {
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| {
            let uv = [x * 0.5 + 0.5, 0.5 - y * 0.5];
            self.vertex(center + right * x + up * y, normal, uv, color)
        });
        let [a, b, c, d] = corners;
        self.indices.extend([a, b, c, a, c, d]);
    }

    /// A tapering branch or trunk.
    fn limb(&mut self, from: Vec3, to: Vec3, thickness: [f32; 2], color: Vec3) {
        const SIDES: u32 = 7;
        let along = (to - from).normalize_or(Vec3::Y);
        let (right, forward) = along.any_orthonormal_pair();
        let first = self.positions.len() as u32;
        for i in 0..=SIDES {
            let angle = i as f32 / SIDES as f32 * TAU;
            let out = right * angle.cos() + forward * angle.sin();
            for (end, radius) in [(from, thickness[0]), (to, thickness[1])] {
                self.vertex(end + out * radius, out, [0.0, 0.0], color);
            }
        }
        for i in 0..SIDES {
            let a = first + i * 2;
            self.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }

    fn build(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
        .with_inserted_indices(Indices::U32(self.indices))
    }
}

/// A spray of leaves on a clear background.
fn leaf_texture() -> Image {
    const SIZE: usize = 256;
    let mut dice = Dice::new(5);
    let leaves: Vec<(Vec2, Vec2, f32, f32)> = (0..75)
        .map(|_| {
            let angle = dice.between(0.0, TAU);
            let middle = Vec2::from_angle(angle) * dice.between(0.0, 0.80).sqrt() * 0.84;
            let points = Vec2::from_angle(angle + dice.between(-1.1, 1.1));
            (
                middle,
                points,
                dice.between(0.11, 0.18),
                dice.between(0.62, 1.0),
            )
        })
        .collect();
    let pixels = (0..SIZE * SIZE)
        .map(|i| {
            let p = Vec2::new((i % SIZE) as f32, (i / SIZE) as f32) / SIZE as f32 * 2.0 - 1.0;
            // Clear pixels keep a leaf colour, so that edges don't turn dark.
            let mut pixel = [0.75, 0.75, 0.75, 0.0];
            for &(middle, points, length, shade) in &leaves {
                let along = (p - middle).dot(points) / length;
                let across = (p - middle).dot(points.perp()) / length;
                if along.abs() < 1.0 && across.abs() < 0.46 * (1.0 - along * along) {
                    let vein = if across.abs() < 0.04 { 0.82 } else { 1.0 };
                    let light = shade * vein;
                    pixel = [light, light, light, 1.0];
                }
            }
            pixel
        })
        .collect();
    noise::with_mipmaps(
        pixels,
        SIZE,
        TextureFormat::Rgba8UnormSrgb,
        ImageAddressMode::ClampToEdge,
    )
}

/// A broad tree. Returns its wood and its leaves.
fn broadleaf(seed: u64) -> (Mesh, Mesh) {
    let mut dice = Dice::new(seed);
    let (mut wood, mut crown) = (Builder::default(), Builder::default());
    let bark = Vec3::new(0.085, 0.062, 0.045);
    let height = dice.between(3.0, 3.8);
    let top = Vec3::new(dice.between(-0.4, 0.4), height, dice.between(-0.4, 0.4));
    wood.limb(Vec3::NEG_Y * 0.6, top, [0.34, 0.19], bark);
    let center = top + Vec3::Y * 1.7;
    for i in 0..9 {
        let angle = i as f32 * 2.4 + dice.between(-0.4, 0.4);
        let out = if i == 0 { 0.0 } else { dice.between(1.1, 2.0) };
        let lump = center
            + Vec3::new(
                angle.cos() * out,
                dice.between(-1.0, 1.3),
                angle.sin() * out,
            );
        let radius = dice.between(1.0, 1.5);
        wood.limb(
            top - Vec3::Y * dice.between(0.0, 0.9),
            lump,
            [0.10, 0.03],
            bark,
        );
        for _ in 0..34 {
            let out = dice.direction();
            let at = lump + out * radius * dice.between(0.72, 1.0);
            let (right, up) = (out + dice.direction() * 0.7)
                .normalize_or(Vec3::Y)
                .any_orthonormal_pair();
            let size = dice.between(0.42, 0.66);
            // Lit as one round crown, darker inside and underneath.
            let normal = (at - center) + out * 0.8 + Vec3::Y * 0.6;
            let light =
                (0.55 + 0.10 * (at.y - center.y) + 0.10 * (at - center).length()).clamp(0.35, 1.05);
            let tint = Vec3::new(
                dice.between(0.13, 0.19),
                dice.between(0.19, 0.25),
                dice.between(0.045, 0.07),
            );
            crown.leaves(at, right * size, up * size, normal, tint * light);
        }
    }
    (wood.build(), crown.build())
}

/// A tall, narrow tree with drooping tiers. Returns its wood and its needles.
fn conifer(seed: u64) -> (Mesh, Mesh) {
    let mut dice = Dice::new(seed);
    let (mut wood, mut crown) = (Builder::default(), Builder::default());
    let height = dice.between(8.5, 10.5);
    wood.limb(
        Vec3::NEG_Y * 0.6,
        Vec3::Y * height,
        [0.26, 0.03],
        Vec3::new(0.075, 0.050, 0.035),
    );
    let tiers = 15;
    for tier in 0..tiers {
        let up = tier as f32 / (tiers - 1) as f32;
        let reach = 2.3 * (1.0 - up).powf(0.8) + 0.25;
        let branches = 5 + ((1.0 - up) * 6.0) as i32;
        for branch in 0..branches {
            let angle = (branch as f32 + dice.between(-0.3, 0.3)) / branches as f32 * TAU
                + tier as f32 * 1.1;
            let out = Vec3::new(angle.cos(), 0.0, angle.sin());
            let droop = (out - Vec3::Y * dice.between(0.35, 0.6)).normalize();
            let start = Vec3::Y * (1.5 + up * (height - 1.6));
            let half = reach * dice.between(0.42, 0.56);
            let light = 0.62 + 0.45 * up;
            let tint = Vec3::new(
                dice.between(0.045, 0.070),
                dice.between(0.095, 0.125),
                dice.between(0.045, 0.060),
            );
            let side = out.cross(Vec3::Y) * half * 0.62;
            let normal = out + Vec3::Y * 0.9;
            crown.leaves(
                start + droop * half,
                side,
                droop * half,
                normal,
                tint * light,
            );
        }
    }
    (wood.build(), crown.build())
}

/// Where trees stand: east, north and size.
fn tree_places(map: &Map) -> Vec<(Vec2, f32)> {
    let mut dice = Dice::new(77);
    let mut places = Vec::new();
    let reach = SURROUNDINGS / CELL_SIZE - 6;
    for y in -reach..map.height() + reach {
        for x in -reach..map.width() + reach {
            let cell = Cell::new(x, y);
            let middle = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * CELL_SIZE as f32;
            let chance = if map.contains(cell) {
                if map.ground(cell) == Ground::Forest {
                    0.42
                } else {
                    0.0
                }
            } else {
                (noise::fractal(middle / 34.0, 3, 31) - 0.47).clamp(0.0, 0.12) * 2.2
            };
            if dice.between(0.0, 1.0) < chance {
                // Stay inside the cell: a trunk must never stand on open ground.
                let at = middle + Vec2::new(dice.between(-0.8, 0.8), dice.between(-0.8, 0.8));
                if drawn_height(map, at.x, at.y) > 1.2 {
                    places.push((at, dice.between(0.8, 1.25)));
                }
            }
        }
    }
    places
}

fn spawn_trees(
    mut commands: Commands,
    current: Res<Match>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let wood = materials.add(StandardMaterial {
        perceptual_roughness: 0.95,
        reflectance: 0.15,
        ..default()
    });
    let leaves = materials.add(StandardMaterial {
        base_color_texture: Some(images.add(leaf_texture())),
        alpha_mode: AlphaMode::AlphaToCoverage,
        cull_mode: None,
        perceptual_roughness: 0.8,
        reflectance: 0.2,
        diffuse_transmission: 0.25,
        ..default()
    });
    let mut kinds = |make: fn(u64) -> (Mesh, Mesh)| -> Vec<_> {
        (0..4)
            .map(|seed| {
                let (trunk, crown) = make(seed);
                (meshes.add(trunk), meshes.add(crown))
            })
            .collect()
    };
    let (broad, tall) = (kinds(broadleaf), kinds(conifer));
    let map = current.0.map();
    let mut dice = Dice::new(12);
    for (at, size) in tree_places(map) {
        // Each wood is mostly of one kind.
        let mix = noise::fractal(at / 60.0, 2, 63) + dice.between(-0.12, 0.12);
        let kinds = if mix > 0.52 { &tall } else { &broad };
        let (trunk, crown) = &kinds[dice.0.below(4) as usize];
        commands
            .spawn((
                Mesh3d(trunk.clone()),
                MeshMaterial3d(wood.clone()),
                Transform::from_xyz(at.x, drawn_height(map, at.x, at.y), -at.y)
                    .with_rotation(Quat::from_rotation_y(dice.between(0.0, TAU)))
                    .with_scale(Vec3::splat(size)),
            ))
            .with_child((Mesh3d(crown.clone()), MeshMaterial3d(leaves.clone())));
    }
}

fn spawn_grass(
    mut commands: Commands,
    current: Res<Match>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    const PATCH: i32 = 24;
    const TUFTS: i32 = 4200;
    let map = current.0.map();
    let material = materials.add(StandardMaterial {
        cull_mode: None,
        perceptual_roughness: 0.9,
        reflectance: 0.15,
        ..default()
    });
    let patches = map.size().x.to_f32() as i32 / PATCH;
    let mut dice = Dice::new(90);
    for i in 0..patches * patches {
        let corner = Vec2::new((i % patches * PATCH) as f32, (i / patches * PATCH) as f32);
        let mut patch = Builder::default();
        for _ in 0..TUFTS {
            let at = corner
                + Vec2::new(
                    dice.between(0.0, PATCH as f32),
                    dice.between(0.0, PATCH as f32),
                );
            let cell = Cell::new(
                (at.x / CELL_SIZE as f32) as i32,
                (at.y / CELL_SIZE as f32) as i32,
            );
            let ground = drawn_height(map, at.x, at.y);
            let lush = noise::fractal(at / 9.0, 3, 52);
            let grows = matches!(map.ground(cell), Ground::Grass | Ground::Forest);
            if !grows || ground < 1.1 || lush < dice.between(0.22, 0.58) {
                continue;
            }
            let dry = noise::fractal(at / 21.0, 3, 71);
            let base = Vec3::new(0.060, 0.088, 0.020).lerp(
                Vec3::new(0.175, 0.165, 0.055),
                ((dry - 0.4) * 3.0).clamp(0.0, 1.0),
            );
            let root = Vec3::new(at.x, ground - 0.04, -at.y);
            for _ in 0..5 {
                let angle = dice.between(0.0, TAU);
                let side = Vec3::new(angle.cos(), 0.0, angle.sin());
                let foot = root + dice.direction() * Vec3::new(0.16, 0.0, 0.16);
                let lean = dice.direction() * Vec3::new(0.16, 0.0, 0.16);
                let tip = foot + lean + Vec3::Y * dice.between(0.22, 0.5) * (0.6 + lush * 0.8);
                let width = side * dice.between(0.025, 0.045);
                // Lit like the ground, so tufts blend into it.
                let a = patch.vertex(foot - width, Vec3::Y, [0.0, 0.0], base * 0.6);
                let b = patch.vertex(foot + width, Vec3::Y, [0.0, 0.0], base * 0.6);
                let c = patch.vertex(tip, Vec3::Y, [0.0, 0.0], base * 1.45);
                patch.indices.extend([a, b, c]);
            }
        }
        if !patch.indices.is_empty() {
            commands.spawn((
                Mesh3d(meshes.add(patch.build())),
                MeshMaterial3d(material.clone()),
                bevy::light::NotShadowCaster,
            ));
        }
    }
}

fn boulder(seed: u64) -> Mesh {
    let mut dice = Dice::new(seed);
    // Slicing a ball with planes gives broad worn faces.
    let cuts: Vec<(Vec3, f32)> = (0..11)
        .map(|_| (dice.direction(), dice.between(0.62, 0.92)))
        .collect();
    let mut mesh = Sphere::new(1.0).mesh().uv(28, 18);
    if let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for position in positions {
            let mut p = Vec3::from_array(*position);
            for &(normal, distance) in &cuts {
                p -= normal * (p.dot(normal) - distance).max(0.0) * 0.9;
            }
            let rough = noise::fractal(Vec2::new(p.x + p.z * 0.7, p.y + p.z * 0.4) * 3.0, 3, 3);
            *position = (p * (0.94 + rough * 0.12)).to_array();
        }
    }
    mesh.compute_smooth_normals();
    mesh
}

fn spawn_boulders(
    mut commands: Commands,
    current: Res<Match>,
    material: Res<GroundMaterialHandle>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let shapes: Vec<_> = (0..5).map(|seed| meshes.add(boulder(seed))).collect();
    let map = current.0.map();
    let mut dice = Dice::new(41);
    for y in 0..map.height() {
        for x in 0..map.width() {
            if map.ground(Cell::new(x, y)) != Ground::Rock || dice.between(0.0, 1.0) > 0.4 {
                continue;
            }
            let at = Vec2::new(
                x as f32 + dice.between(0.3, 0.7),
                y as f32 + dice.between(0.3, 0.7),
            ) * CELL_SIZE as f32;
            // Mostly small, with a few large ones.
            let size = 0.45 + 1.5 * dice.between(0.0, 1.0).powi(3);
            commands.spawn((
                Mesh3d(shapes[dice.0.below(5) as usize].clone()),
                MeshMaterial3d(material.0.clone()),
                Transform::from_xyz(at.x, drawn_height(map, at.x, at.y) + size * 0.2, -at.y)
                    .with_rotation(Quat::from_rotation_y(dice.between(0.0, TAU)))
                    .with_scale(Vec3::new(1.0, dice.between(0.6, 0.9), 0.85) * size),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trees_on_the_map_stand_only_in_forest() {
        let map = Map::river_valley(0);
        let mut inside = 0;
        for (at, _) in tree_places(&map) {
            let cell = (at / CELL_SIZE as f32).floor();
            let cell = Cell::new(cell.x as i32, cell.y as i32);
            if map.contains(cell) {
                assert_eq!(map.ground(cell), Ground::Forest, "tree at {at}");
                inside += 1;
            }
        }
        assert!(inside > 50, "only {inside} trees");
    }
}
