//! Draws the simulation's map: ground and river.

use bevy::{
    asset::{RenderAssetUsages, embedded_asset, embedded_path},
    mesh::{Indices, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    prelude::*,
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};
use cairnhold_sim::{Cell, Fx, Ground, Map, Vec2 as SimVec2, WATER_LEVEL};

use crate::{Match, noise};

/// Metres of scenery drawn beyond each edge of the map.
pub const SURROUNDINGS: i32 = 150;

pub type GroundMaterial = ExtendedMaterial<StandardMaterial, GroundLook>;
type WaterMaterial = ExtendedMaterial<StandardMaterial, WaterLook>;

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct GroundLook {
    #[texture(100)]
    #[sampler(101)]
    noise: Handle<Image>,
}

impl MaterialExtension for GroundLook {
    fn fragment_shader() -> ShaderRef {
        embedded("ground.wesl")
    }
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
struct WaterLook {
    #[texture(100)]
    #[sampler(101)]
    noise: Handle<Image>,
}

impl MaterialExtension for WaterLook {
    fn fragment_shader() -> ShaderRef {
        embedded("water.wesl")
    }
}

fn embedded(file: &str) -> ShaderRef {
    let path = bevy::asset::AssetPath::from_path_buf(embedded_path!(file)).with_source("embedded");
    ShaderRef::Path(path)
}

/// The material for ground, crags and boulders.
#[derive(Resource)]
pub struct GroundMaterialHandle(pub Handle<GroundMaterial>);

pub struct TerrainPlugin;

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "ground.wesl");
        embedded_asset!(app, "water.wesl");
        app.add_plugins((
            MaterialPlugin::<GroundMaterial>::default(),
            MaterialPlugin::<WaterMaterial>::default(),
        ))
        .add_systems(PreStartup, spawn);
    }
}

fn point(x: f32, y: f32) -> SimVec2 {
    let fixed = |v: f32| Fx::ratio((v * 64.0).round() as i32, 64);
    SimVec2::new(fixed(x), fixed(y))
}

/// Where a point on the map is drawn. East is +x and north is -z.
pub fn to_world(map: &Map, point: SimVec2) -> Vec3 {
    Vec3::new(
        point.x.to_f32(),
        map.height_at(point).to_f32(),
        -point.y.to_f32(),
    )
}

/// Height of the drawn ground, in metres east and north of the map's corner.
///
/// It is the simulation's height wherever soldiers can walk. Crags get extra
/// roughness, and hills rise beyond the map's edges.
pub fn drawn_height(map: &Map, x: f32, y: f32) -> f32 {
    let at = point(x, y);
    let height = map.height_at(at).to_f32();
    let size = map.size();
    let outside = |v: f32, max: f32| (-v).max(v - max).max(0.0);
    let beyond = Vec2::new(outside(x, size.x.to_f32()), outside(y, size.y.to_f32())).length();
    let p = Vec2::new(x, y);
    if beyond > 0.0 {
        // Leave the river's valley open, so it runs off into the distance.
        let land = ((height - 0.5) / 2.0).clamp(0.0, 1.0);
        let rise = (beyond / 90.0).min(1.6).powf(1.4);
        return height + land * rise * (4.0 + 34.0 * noise::fractal(p / 70.0, 5, 5).powf(1.5));
    }
    let cell = Cell::containing(at);
    let surrounded = (-1..=1).all(|dy| {
        (-1..=1).all(|dx| map.ground(Cell::new(cell.x + dx, cell.y + dy)) == Ground::Rock)
    });
    if surrounded {
        height + (noise::fractal(p / 9.0, 2, 9) - 0.5) * 2.4
    } else {
        height
    }
}

/// A square of ground: `corner` is south-west, `side` is in metres.
fn ground_mesh(map: &Map, corner: IVec2, side: i32) -> Mesh {
    let height = |x: i32, y: i32| drawn_height(map, x as f32, y as f32);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for y in corner.y..=corner.y + side {
        for x in corner.x..=corner.x + side {
            positions.push([x as f32, height(x, y), -y as f32]);
            normals.push(
                Vec3::new(
                    height(x - 1, y) - height(x + 1, y),
                    2.0,
                    height(x, y + 1) - height(x, y - 1),
                )
                .normalize()
                .to_array(),
            );
        }
    }
    grid(side as u32, |_| true)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
}

/// The river's surface, wherever the ground is near or below it.
fn water_mesh(map: &Map) -> Mesh {
    let side = map.size().x.to_f32() as i32 + 2 * SURROUNDINGS;
    let level = WATER_LEVEL.to_f32();
    let mut positions = Vec::new();
    let mut depths = Vec::new();
    for y in 0..=side {
        for x in 0..=side {
            let (x, y) = ((x - SURROUNDINGS) as f32, (y - SURROUNDINGS) as f32);
            positions.push([x, level, -y]);
            depths.push(level - drawn_height(map, x, y));
        }
    }
    let row = side as usize + 1;
    let mesh = grid(side as u32, |i| {
        [i, i + 1, i + row, i + row + 1]
            .iter()
            .any(|&corner| depths[corner] > 0.0)
    });
    let colors: Vec<_> = depths.iter().map(|d| [d / 4.0, 1.0, 0.0, 1.0]).collect();
    let count = positions.len();
    mesh.with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; count])
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
}

/// Triangles for a square grid of points, `side` squares each way, rows going
/// north. Keeps the squares whose first point `keep` accepts.
fn grid(side: u32, keep: impl Fn(usize) -> bool) -> Mesh {
    let row = side + 1;
    let indices = (0..side * side)
        .map(|i| i / side * row + i % side)
        .filter(|&i| keep(i as usize))
        .flat_map(|i| [i, i + 1, i + row + 1, i, i + row + 1, i + row])
        .collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_indices(Indices::U32(indices))
}

fn spawn(
    mut commands: Commands,
    current: Res<Match>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut grounds: ResMut<Assets<GroundMaterial>>,
    mut waters: ResMut<Assets<WaterMaterial>>,
) {
    let map = current.0.map();
    let noise = images.add(noise::texture());
    let ground = grounds.add(GroundMaterial {
        base: StandardMaterial {
            reflectance: 0.25,
            ..default()
        },
        extension: GroundLook {
            noise: noise.clone(),
        },
    });
    // In squares, so that those out of view aren't drawn.
    let total = map.size().x.to_f32() as i32 + 2 * SURROUNDINGS;
    const PARTS: i32 = 6;
    let side = total.div_euclid(PARTS);
    for y in 0..PARTS {
        for x in 0..PARTS {
            let corner = IVec2::new(x, y) * side - SURROUNDINGS;
            commands.spawn((
                Mesh3d(meshes.add(ground_mesh(map, corner, side))),
                MeshMaterial3d(ground.clone()),
            ));
        }
    }
    commands.insert_resource(GroundMaterialHandle(ground));
    commands.spawn((
        Mesh3d(meshes.add(water_mesh(map))),
        MeshMaterial3d(waters.add(WaterMaterial {
            base: StandardMaterial {
                alpha_mode: AlphaMode::Blend,
                ..default()
            },
            extension: WaterLook { noise },
        })),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ground_is_drawn_where_soldiers_walk() {
        let map = Map::river_valley(3);
        for y in 0..map.height() {
            for x in 0..map.width() {
                let cell = Cell::new(x, y);
                if map.passable(cell) {
                    let center = cell.center();
                    let drawn = drawn_height(&map, center.x.to_f32(), center.y.to_f32());
                    let error = (drawn - map.height_at(center).to_f32()).abs();
                    assert!(error < 0.01, "off by {error} at {cell:?}");
                }
            }
        }
    }

    #[test]
    fn grid_faces_up_and_skips_unwanted_squares() {
        let Some(Indices::U32(all)) = grid(2, |_| true).indices().cloned() else {
            panic!("expected 32-bit indices");
        };
        assert_eq!(all.len(), 24);
        // East then north-east: anticlockwise from above, so it faces up.
        assert_eq!(all[..3], [0, 1, 4]);
        assert_eq!(grid(2, |i| i == 0).indices().unwrap().len(), 6);
    }
}
