//! Draws walls. Each piece reaches to the pieces beside it, so they look like one.

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use bevy::prelude::*;
use cairnhold_sim::{
    Building, BuildingId, Cell, Map, PlayerId, River, Visibility, WALL_TOP, WATER_LEVEL,
};

use crate::{
    Match,
    builder::Builder,
    buildings::{Falling, Looks},
    models::{FOOTING, PALE_STONE, STONE},
    replay::Follows,
    terrain::{drawn_height, point},
};

/// Metres from the ground to where soldiers would walk.
pub const HEIGHT: f32 = 3.6;
/// Half as wide as the wall.
const HALF: f32 = 0.85;
/// Pieces from one turret to the next.
const TURRETS: i32 = 9;

/// The height at which one stands somewhere: on the ground, ice, stairs or a wall.
pub fn standing_height(map: &Map, x: f32, y: f32) -> f32 {
    let mut ground = drawn_height(map, x, y);
    if map.river() == River::Ice {
        ground = ground.max(WATER_LEVEL.to_f32());
    }
    let cell = Cell::containing(point(x, y));
    let climb = map.climb(cell);
    if climb == 0 || climb == WALL_TOP {
        return ground + if climb == 0 { 0.0 } else { HEIGHT };
    }
    // Up is towards the other half of the stairs from the lower one, and away from it
    // from the upper one.
    let other = 3 - climb;
    let up = SIDES
        .into_iter()
        .find(|side| map.climb(Cell::new(cell.x + side.x, cell.y + side.y)) == other)
        .map_or(Vec2::ZERO, |side| {
            side.as_vec2() * if climb == 1 { 1.0 } else { -1.0 }
        });
    let middle = cell.center();
    let from_middle = Vec2::new(x - middle.x.to_f32(), y - middle.y.to_f32());
    let share = (from_middle.dot(up) + 1.0) / 2.0;
    ground + HEIGHT / 2.0 * (f32::from(climb - 1) + share.clamp(0.0, 1.0))
}

/// Whether there are pieces to the east, north, west and south.
pub type Links = [bool; 4];

const SIDES: [IVec2; 4] = [IVec2::X, IVec2::Y, IVec2::NEG_X, IVec2::NEG_Y];

#[derive(Component)]
pub struct DrawnWall {
    building: BuildingId,
    links: Links,
}

/// The cells of walls and gates, to look up neighbours in.
pub fn wall_cells<'a>(
    buildings: impl Iterator<Item = &'a Building>,
) -> BTreeMap<(i32, i32), PlayerId> {
    buildings
        .filter(|building| building.stats().wall || building.stats().gate)
        .flat_map(|b| {
            let cells = b.site().cells(b.stats().size);
            cells.map(|cell| ((cell.x, cell.y), b.owner()))
        })
        .collect()
}

pub fn links(cell: Cell, is_wall: impl Fn((i32, i32)) -> bool) -> Links {
    SIDES.map(|side| is_wall((cell.x + side.x, cell.y + side.y)))
}

/// The end of a stretch of wall, in metres east and north of the middle of the cell.
#[derive(Clone, Copy)]
struct End {
    at: Vec2,
    /// From the middle of the wall to one of its sides. At the edge of a cell it goes
    /// along that edge, so that the next piece starts the same.
    side: Vec2,
}

struct Piece<'a> {
    f: &'a mut Builder,
    map: &'a Map,
    /// The middle of its cell, in metres east and north.
    middle: Vec2,
    /// What to take away from every place.
    origin: Vec3,
}

impl Piece<'_> {
    /// A place on the wall, at a height above the ground there. Across the wall it is
    /// level.
    fn at(&self, end: End, out: f32, height: f32) -> Vec3 {
        let on = self.middle + end.at;
        let ground = drawn_height(self.map, on.x, on.y);
        let at = on + end.side * out;
        Vec3::new(at.x, ground + height, -at.y) - self.origin
    }

    /// A stretch between two ends, from `inner` to `outer` of the way to one side.
    fn stretch(
        &mut self,
        [from, to]: [End; 2],
        [inner, outer]: [f32; 2],
        [low, high]: [f32; 2],
        color: Vec3,
    ) {
        let [a, b, c, d] = [(from, outer), (to, outer), (to, inner), (from, inner)]
            .map(|(end, out)| (self.at(end, out, low), self.at(end, out, high)));
        for (one, two) in [(a, b), (b, c), (c, d), (d, a)] {
            self.f.face(&[one.0, two.0, two.1, one.1], color);
        }
        self.f.face(&[a.1, b.1, c.1, d.1], color);
    }

    fn wall(&mut self, from: End, mut to: End) {
        // The same side of both ends.
        let along = to.at - from.at;
        let right = Vec2::new(along.y, -along.x);
        let mut from = from;
        for end in [&mut from, &mut to] {
            if end.side.dot(right) < 0.0 {
                end.side = -end.side;
            }
        }
        let ends = [from, to];
        let between = |share: f32| End {
            at: from.at.lerp(to.at, share),
            side: from.side.lerp(to.side, share),
        };
        self.stretch(ends, [-1.0, 1.0], [-FOOTING, HEIGHT], STONE);
        self.stretch(ends, [-1.12, 1.12], [-FOOTING, 0.55], STONE * 0.8);
        self.stretch(ends, [-1.1, 1.1], [HEIGHT - 0.22, HEIGHT], PALE_STONE);
        let teeth = if along.length() > 1.2 { 2 } else { 1 };
        for side in [[0.78, 1.1], [-1.1, -0.78]] {
            self.stretch(ends, side, [HEIGHT, HEIGHT + 0.45], STONE);
            for tooth in 0..teeth {
                let start = (tooth as f32 + 0.25) / teeth as f32;
                let tooth = [between(start), between(start + 0.5 / teeth as f32)];
                self.stretch(tooth, side, [HEIGHT + 0.45, HEIGHT + 0.95], PALE_STONE);
            }
        }
    }

    fn turret(&mut self) {
        const CORNERS: usize = 8;
        let here = End {
            at: Vec2::ZERO,
            side: Vec2::ZERO,
        };
        let base = self.at(here, 0.0, 0.0);
        let ring = |radius: f32, height: f32| {
            [0, 1, 2, 3, 4, 5, 6, 7].map(|i| {
                let angle = (i as f32 + 0.5) / CORNERS as f32 * TAU;
                base + Vec3::new(angle.sin() * radius, height, angle.cos() * radius)
            })
        };
        let top = HEIGHT + 0.35;
        for (radii, heights, color) in [
            ([1.45, 1.45], [-FOOTING, 0.6], STONE * 0.8),
            ([1.3, 1.3], [0.6, top - 0.5], STONE),
            ([1.3, 1.5], [top - 0.5, top], PALE_STONE),
        ] {
            let (low, high) = (ring(radii[0], heights[0]), ring(radii[1], heights[1]));
            for i in 0..CORNERS {
                let next = (i + 1) % CORNERS;
                self.f
                    .face(&[low[i], low[next], high[next], high[i]], color);
            }
            self.f.face(&high, color);
        }
        for i in 0..CORNERS {
            let angle = i as f32 / CORNERS as f32 * TAU;
            let turn = Quat::from_rotation_y(angle);
            let at = base + turn * Vec3::new(0.0, top + 0.4, 1.28);
            let half = Vec3::new(0.3, 0.4, 0.14);
            self.f.block(at, half, turn, PALE_STONE);
        }
    }
}

/// Adds a piece of wall, with its places counted from `origin`.
pub fn add_piece(f: &mut Builder, map: &Map, cell: Cell, links: Links, origin: Vec3) {
    let middle = cell.center();
    let mut piece = Piece {
        f,
        map,
        middle: Vec2::new(middle.x.to_f32(), middle.y.to_f32()),
        origin,
    };
    let edges: Vec<End> = SIDES
        .iter()
        .zip(links)
        .filter(|(_, linked)| *linked)
        .map(|(side, _)| End {
            at: side.as_vec2(),
            side: side.as_vec2().perp() * HALF,
        })
        .collect();
    let straight = links[0] == links[2];
    match edges[..] {
        // Straight on, or across the corner, so that a slanting wall has no steps.
        [from, to] => piece.wall(from, to),
        _ => {
            for &edge in &edges {
                let middle = End {
                    at: Vec2::ZERO,
                    ..edge
                };
                piece.wall(edge, middle);
            }
        }
    }
    let spaced = straight && (cell.x + cell.y).rem_euclid(TURRETS) == 0;
    if edges.len() != 2 || spaced {
        piece.turret();
    }
}

/// Where a piece of wall stands.
fn place(map: &Map, cell: Cell) -> Vec3 {
    let middle = cell.center();
    let (x, y) = (middle.x.to_f32(), middle.y.to_f32());
    Vec3::new(x, drawn_height(map, x, y), -y)
}

/// Keeps the drawn walls the same as those the player sees.
pub fn draw_walls(
    mut commands: Commands,
    current: Res<Match>,
    looks: Res<Looks>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut drawn: Query<(
        Entity,
        &mut DrawnWall,
        &mut Transform,
        &mut Mesh3d,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
) {
    let (map, view) = (current.0.map(), current.view());
    let mut walls: BTreeMap<BuildingId, &Building> = view
        .buildings()
        .filter(|building| building.stats().wall)
        .map(|building| (building.id(), building))
        .collect();
    let cells = wall_cells(view.buildings());
    let links_of = |building: &Building| {
        let is_own = |cell| cells.get(&cell) == Some(&building.owner());
        links(building.site().corner, is_own)
    };
    let shape = |building: &Building, links: Links| {
        let cell = building.site().corner;
        let mut f = Builder::default();
        add_piece(&mut f, map, cell, links, place(map, cell));
        f.build()
    };
    for (entity, mut piece, mut transform, mut mesh, mut material) in &mut drawn {
        let Some(building) = walls.remove(&piece.building) else {
            commands
                .entity(entity)
                .remove::<DrawnWall>()
                .insert(Falling(1.0));
            continue;
        };
        let links = links_of(building);
        if piece.links != links {
            piece.links = links;
            mesh.0 = meshes.add(shape(building, links));
        }
        let look = looks.of(building);
        if material.0 != *look {
            material.0 = look.clone();
        }
        let risen = building.progress().to_f32().max(0.04);
        if transform.scale.y != risen {
            transform.scale.y = risen;
        }
    }
    for building in walls.into_values() {
        let links = links_of(building);
        let risen = building.progress().to_f32().max(0.04);
        commands.spawn((
            Follows,
            DrawnWall {
                building: building.id(),
                links,
            },
            Mesh3d(meshes.add(shape(building, links))),
            MeshMaterial3d(looks.of(building).clone()),
            Transform::from_translation(place(map, building.site().corner))
                .with_scale(Vec3::new(1.0, risen, 1.0)),
        ));
    }
}

/// Stones where a wall was.
#[derive(Component)]
pub struct DrawnRubble(Cell);

pub struct RubbleLook {
    heaps: [Handle<Mesh>; 3],
    material: Handle<StandardMaterial>,
}

/// Broken blocks across a cell, low enough to walk over.
fn heap(seed: u32) -> Mesh {
    let mut f = Builder::default();
    // Any well mixed numbers will do.
    let mut state = seed.wrapping_mul(0x9E37_79B9) | 1;
    let mut dice = |low: f32, high: f32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        low + (high - low) * (state >> 8) as f32 / (1 << 24) as f32
    };
    for i in 0..22 {
        let at = Vec3::new(dice(-1.2, 1.2), dice(-0.08, 0.10), dice(-1.2, 1.2));
        let size = if i < 5 { 0.34 } else { 0.18 };
        let half = Vec3::new(dice(0.6, 1.0), dice(0.4, 0.7), dice(0.6, 1.0)) * size;
        let turn = Quat::from_euler(
            EulerRot::YXZ,
            dice(0.0, TAU),
            dice(-0.5, 0.5),
            dice(-0.5, 0.5),
        );
        let color = if i % 3 == 0 { PALE_STONE } else { STONE };
        f.block(at, half, turn, color * dice(0.65, 1.0));
    }
    f.build()
}

/// Shows rubble that the player has seen, until they see it gone.
pub fn draw_rubble(
    mut commands: Commands,
    current: Res<Match>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut look: Local<Option<RubbleLook>>,
    drawn: Query<(Entity, &DrawnRubble)>,
) {
    let (map, view) = (current.0.map(), current.view());
    let is_seen = |cell| view.visibility(cell) == Visibility::Visible;
    for (entity, heap) in &drawn {
        if !map.is_rubble(heap.0) && is_seen(heap.0) {
            commands.entity(entity).despawn();
        }
    }
    let look = look.get_or_insert_with(|| RubbleLook {
        heaps: [1, 2, 3].map(|seed| meshes.add(heap(seed))),
        material: materials.add(StandardMaterial {
            perceptual_roughness: 0.95,
            reflectance: 0.2,
            ..default()
        }),
    });
    for cell in map.rubble().filter(|&cell| is_seen(cell)) {
        if drawn.iter().any(|(_, heap)| heap.0 == cell) {
            continue;
        }
        let kind = (cell.x + cell.y * 2).rem_euclid(3) as usize;
        let turn = Quat::from_rotation_y((cell.x * 3 + cell.y) as f32 * TAU / 4.0);
        commands.spawn((
            DrawnRubble(cell),
            Mesh3d(look.heaps[kind].clone()),
            MeshMaterial3d(look.material.clone()),
            Transform::from_translation(place(map, cell)).with_rotation(turn),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn positions(map: &Map, cell: Cell, links: Links) -> Vec<Vec3> {
        let mut f = Builder::default();
        add_piece(&mut f, map, cell, links, Vec3::ZERO);
        f.positions
    }

    #[test]
    fn pieces_meet_at_the_edge_between_them() {
        let map = Map::river_valley(0);
        // One goes on to the west and the other turns north.
        let one = positions(&map, Cell::new(60, 30), [true, false, true, false]);
        let two = positions(&map, Cell::new(61, 30), [false, true, true, false]);
        let edge = 122.0;
        let ends = |all: &[Vec3]| {
            let mut ends: Vec<_> = all
                .iter()
                .filter(|at| (at.x - edge).abs() < 0.001)
                .map(|at| at.to_array().map(|v| (v * 1000.0).round() as i64))
                .collect();
            ends.sort();
            ends.dedup();
            ends
        };
        let (one, two) = (ends(&one), ends(&two));
        assert!(one.len() >= 8, "{one:?}");
        assert_eq!(one, two);
    }

    #[test]
    fn stairs_rise_evenly_to_the_top() {
        let mut sim = crate::first_match();
        let me = crate::PLAYER;
        sim.found_wall(me, "wall", Cell::new(135, 49), Cell::new(141, 49));
        let corner = Cell::new(137, 47);
        let site = cairnhold_sim::Site { corner, turns: 0 };
        sim.found(me, "stairs", site).unwrap();
        let above = |y: f32| {
            let map = sim.map();
            standing_height(map, 276.0, y) - drawn_height(map, 276.0, y)
        };
        assert_eq!(above(93.9), 0.0);
        for i in 0..=20 {
            let share = i as f32 / 20.0;
            let height = above(94.01 + share * 3.98);
            assert!(
                (height - share * HEIGHT).abs() < 0.03,
                "{height} at {share}"
            );
        }
        assert!((above(99.0) - HEIGHT).abs() < 0.001);
    }

    #[test]
    fn the_top_follows_the_ground() {
        let map = Map::river_valley(0);
        for x in 20..70 {
            let cell = Cell::new(x, 30);
            let all = positions(&map, cell, [true, false, true, false]);
            for at in all
                .iter()
                .filter(|at| (at.x - x as f32 * 2.0).abs() < 0.001)
            {
                let up = at.y - drawn_height(&map, at.x, 61.0);
                assert!((-FOOTING - 0.01..HEIGHT + 1.0).contains(&up), "{up}");
            }
        }
    }
}
