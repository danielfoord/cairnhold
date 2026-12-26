//! The shapes of buildings. Each stands around the origin with its front towards
//! +z, and has footings that reach below the ground for slopes.

use std::f32::consts::TAU;

use bevy::prelude::*;
use cairnhold_sim::{BuildingStats, CELL_SIZE, Faction};

use crate::builder::Builder;

/// Metres that the footings go down.
pub const FOOTING: f32 = 2.4;

const PLASTER: Vec3 = Vec3::new(0.560, 0.500, 0.370);
const TEAL: Vec3 = Vec3::new(0.012, 0.130, 0.140);
const SLATE: Vec3 = Vec3::new(0.030, 0.105, 0.115);
const WOOD: Vec3 = Vec3::new(0.210, 0.125, 0.060);
const DARK_WOOD: Vec3 = Vec3::new(0.110, 0.066, 0.034);
pub const STONE: Vec3 = Vec3::new(0.300, 0.285, 0.250);
pub const PALE_STONE: Vec3 = Vec3::new(0.430, 0.405, 0.345);
const STRAW: Vec3 = Vec3::new(0.520, 0.390, 0.130);
const IRON: Vec3 = Vec3::new(0.110, 0.115, 0.125);
const EARTH: Vec3 = Vec3::new(0.190, 0.150, 0.092);
const DARK: Vec3 = Vec3::new(0.020, 0.018, 0.016);

const ROOT: Vec3 = Vec3::new(0.105, 0.066, 0.040);
const BARK: Vec3 = Vec3::new(0.150, 0.098, 0.058);
const MOSS: Vec3 = Vec3::new(0.075, 0.115, 0.022);
const BONE: Vec3 = Vec3::new(0.520, 0.460, 0.330);
const AMBER: Vec3 = Vec3::new(1.000, 0.420, 0.040);

/// The shape of a kind of building, or `None` if it has none.
pub fn building(kind: &str, stats: &BuildingStats) -> Option<Mesh> {
    let (faction, size) = (stats.faction, stats.size);
    let mut f = Builder::default();
    let ground = match faction {
        Faction::Valemark => [STONE * 0.8, EARTH],
        Faction::HollowCourt => [ROOT * 1.1, ROOT.lerp(MOSS, 0.55)],
        Faction::Neutral => [EARTH * 0.8, EARTH],
    };
    yard(&mut f, size, ground);
    // A barrow covers all of its yard.
    if faction == Faction::HollowCourt && !stats.raised {
        moss(&mut f, size);
    }
    match kind {
        "bridgehold" => bridgehold(&mut f),
        "millstead" => millstead(&mut f),
        "muster_hall" => muster_hall(&mut f),
        "weir_range" => weir_range(&mut f),
        "ford_stables" => ford_stables(&mut f),
        "hammer_mill" => hammer_mill(&mut f),
        "gate" => gate(&mut f),
        "stairs" => stairs(&mut f),
        "heartwood" => heartwood(&mut f),
        "rootdelve" => rootdelve(&mut f),
        "moss_warren" => moss_warren(&mut f),
        "thorn_hollow" => thorn_hollow(&mut f),
        "stag_ring" => stag_ring(&mut f),
        "ember_hoard" => ember_hoard(&mut f),
        "barrow" => barrow(&mut f),
        "toll_post" => toll_post(&mut f),
        "reaver_camp" => reaver_camp(&mut f),
        _ => return None,
    }
    Some(f.build())
}

/// Level ground to build on, with sides that slope down to the real ground.
fn yard(f: &mut Builder, size: (i32, i32), [side, top]: [Vec3; 2]) {
    let half = |cells: i32| (cells * CELL_SIZE) as f32 / 2.0;
    let (x, z) = (half(size.0), half(size.1));
    // Eight corners, so that it doesn't look like a box.
    let ring = |out: f32, y: f32| {
        let (x, z, cut) = (x + out, z + out, 1.3);
        [
            v(x - cut, y, z),
            v(x, y, z - cut),
            v(x, y, cut - z),
            v(x - cut, y, -z),
            v(cut - x, y, -z),
            v(-x, y, cut - z),
            v(-x, y, z - cut),
            v(cut - x, y, z),
        ]
    };
    let (low, high) = (ring(0.4, -FOOTING), ring(-0.25, 0.1));
    for i in 0..8 {
        let next = (i + 1) % 8;
        f.face(&[low[i], low[next], high[next], high[i]], side);
    }
    f.face(&high, top);
}

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Patches of moss along the edges of a yard.
fn moss(f: &mut Builder, size: (i32, i32)) {
    let half = |cells: i32| (cells * CELL_SIZE) as f32 / 2.0 - 0.75;
    for (i, out) in around(17).enumerate() {
        let reach = out / out.x.abs().max(out.z.abs());
        let at = v(reach.x * half(size.0), 0.02, reach.z * half(size.1));
        let wide = 0.55 + (i * 5 % 7) as f32 * 0.09;
        let color = MOSS * (0.85 + (i * 3 % 5) as f32 * 0.12);
        f.blob(
            at * 0.96,
            v(wide * 1.3, 0.24, wide),
            Quat::from_rotation_y(i as f32),
            color,
        );
    }
}

/// Directions around a circle, starting at the front.
fn around(count: usize) -> impl Iterator<Item = Vec3> {
    (0..count).map(move |i| {
        let angle = i as f32 / count as f32 * TAU;
        v(angle.sin(), 0.0, angle.cos())
    })
}

/// A box standing on a height: `size` is its full width, height and depth.
fn stand(f: &mut Builder, foot: Vec3, size: Vec3, color: Vec3) {
    f.block(
        foot + Vec3::Y * size.y / 2.0,
        size / 2.0,
        Quat::IDENTITY,
        color,
    );
}

/// A plastered house with timber posts, a stone footing and a slate roof whose
/// ridge runs from side to side.
fn house(f: &mut Builder, at: Vec3, size: Vec3, roof: f32) {
    let (x, z) = (size.x / 2.0, size.z / 2.0);
    let footing = v(size.x + 0.3, FOOTING + 0.5, size.z + 0.3);
    stand(f, at - Vec3::Y * FOOTING, footing, STONE);
    stand(f, at, size, PLASTER);
    let posts = (size.x / 1.6).round().max(1.0) as i32;
    for i in 0..=posts {
        let along = -x + size.x * i as f32 / posts as f32;
        for side in [-z, z] {
            stand(f, at + v(along, 0.0, side), v(0.18, size.y, 0.14), WOOD);
        }
    }
    for side in [-z, z] {
        for height in [size.y * 0.52, size.y - 0.14] {
            stand(f, at + v(0.0, height, side), v(size.x, 0.14, 0.12), WOOD);
        }
    }
    f.gable(
        at + Vec3::Y * size.y,
        v(x + 0.35, roof, z + 0.45),
        SLATE,
        PLASTER,
    );
    let ridge = at + Vec3::Y * (size.y + roof + 0.03);
    f.limb(
        ridge - Vec3::X * (x + 0.4),
        ridge + Vec3::X * (x + 0.4),
        [0.1, 0.1],
        TEAL,
    );
}

/// A dark way in with a wooden frame, on a wall that faces the front.
fn door(f: &mut Builder, at: Vec3, width: f32, height: f32) {
    stand(f, at, v(width, height, 0.12), DARK);
    for side in [-1.0, 1.0] {
        stand(
            f,
            at + v(side * width / 2.0, 0.0, 0.05),
            v(0.16, height, 0.16),
            DARK_WOOD,
        );
    }
    stand(
        f,
        at + v(0.0, height, 0.05),
        v(width + 0.4, 0.18, 0.2),
        DARK_WOOD,
    );
}

/// A round tower with a slate cone.
fn tower(f: &mut Builder, at: Vec3, radius: f32, height: f32) {
    let up = |y: f32| at + Vec3::Y * y;
    f.limb(up(-FOOTING), up(height), [radius * 1.12, radius], STONE);
    f.limb(
        up(height),
        up(height + 0.5),
        [radius * 1.0, radius * 1.22],
        PALE_STONE,
    );
    f.limb(
        up(height + 0.5),
        up(height + 1.1),
        [radius * 1.22; 2],
        PALE_STONE,
    );
    f.limb(
        up(height + 1.1),
        up(height + 1.1 + radius * 2.1),
        [radius * 1.38, 0.04],
        SLATE,
    );
    f.blob(
        up(height + 1.15 + radius * 2.1),
        Vec3::splat(0.13),
        Quat::IDENTITY,
        STRAW,
    );
    for out in around(5) {
        let slit = at + out * radius * 1.0 + Vec3::Y * height * 0.68;
        f.block(
            slit,
            v(0.10, 0.42, 0.10),
            Quat::from_rotation_y(out.x.atan2(out.z)),
            DARK,
        );
    }
}

/// Cloth on a pole, that ends in two points.
fn banner(f: &mut Builder, at: Vec3, height: f32, cloth: Vec3, trim: Vec3, pole: Vec3) {
    let top = at + Vec3::Y * height;
    f.limb(at - Vec3::Y * 0.3, top, [0.07, 0.05], pole);
    f.blob(top, Vec3::splat(0.12), Quat::IDENTITY, trim);
    let arm = top - Vec3::Y * 0.35;
    f.limb(
        arm - Vec3::X * 0.12,
        arm + Vec3::X * 1.2,
        [0.04, 0.03],
        pole,
    );
    for (from, to, forward, color) in [
        (0.0, 0.5, 0.0, cloth),
        (0.5, 1.0, 0.0, cloth),
        (0.4, 0.6, 0.02, trim),
        (0.4, 0.6, -0.02, trim),
    ] {
        let corner = |along: f32, down: f32| {
            let length = 2.4 - 0.5 * (1.0 - (along * 2.0 - 1.0_f32).abs());
            arm + v(
                0.08 + 1.0 * along,
                -down * length,
                (down * 4.0).sin() * 0.1 + forward,
            )
        };
        let steps = 6;
        let first = f.positions.len() as u32;
        for step in 0..=steps {
            let down = step as f32 / steps as f32;
            for along in [from, to] {
                f.vertex(corner(along, down), Vec3::Z, [0.0, 0.0], color);
            }
        }
        for step in 0..steps {
            let a = first + step * 2;
            f.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }
}

fn teal_banner(f: &mut Builder, at: Vec3, height: f32) {
    banner(f, at, height, TEAL, PLASTER, WOOD);
}

/// Posts with two rails, from one point to another.
fn fence(f: &mut Builder, from: Vec3, to: Vec3) {
    let count = ((to - from).length() / 1.3).round().max(1.0) as i32;
    for i in 0..=count {
        let post = from.lerp(to, i as f32 / count as f32);
        f.limb(
            post - Vec3::Y * 0.8,
            post + Vec3::Y * 1.05,
            [0.075, 0.06],
            WOOD,
        );
    }
    for height in [0.45, 0.85] {
        f.limb(
            from + Vec3::Y * height,
            to + Vec3::Y * height,
            [0.05, 0.045],
            WOOD,
        );
    }
}

fn barrel(f: &mut Builder, at: Vec3) {
    f.limb(at, at + Vec3::Y * 0.4, [0.24, 0.30], WOOD);
    f.limb(at + Vec3::Y * 0.4, at + Vec3::Y * 0.8, [0.30, 0.24], WOOD);
    f.limb(at + Vec3::Y * 0.36, at + Vec3::Y * 0.44, [0.31, 0.31], IRON);
    f.blob(
        at + Vec3::Y * 0.8,
        v(0.23, 0.03, 0.23),
        Quat::IDENTITY,
        DARK_WOOD,
    );
}

fn hay(f: &mut Builder, at: Vec3, size: f32) {
    f.blob(
        at + Vec3::Y * 0.3 * size,
        v(0.9, 0.7, 0.8) * size,
        Quat::IDENTITY,
        STRAW,
    );
}

/// Where the flag of an outpost hangs, above the yard.
const FLAGSTAFF: Vec3 = Vec3::new(-1.9, 0.0, 1.9);

/// A toll house with a barrier over the road, and a bare staff for a flag.
fn toll_post(f: &mut Builder) {
    // Field stones below, boards above, and thatch.
    let at = v(0.3, 0.0, -0.9);
    stand(f, at - Vec3::Y * FOOTING, v(3.7, FOOTING + 1.1, 2.9), STONE);
    stand(f, at + Vec3::Y * 1.1, v(3.5, 1.4, 2.7), WOOD);
    for x in [-1.75, -0.6, 0.6, 1.75] {
        for z in [-1.36, 1.36] {
            stand(f, at + v(x, 1.1, z), v(0.16, 1.4, 0.12), DARK_WOOD);
        }
    }
    f.gable(at + Vec3::Y * 2.5, v(2.1, 1.5, 1.75), STRAW * 0.75, WOOD);
    door(f, v(0.3, 0.0, 0.55), 1.0, 1.9);
    // A chimney of field stones.
    stand(f, v(1.6, 2.2, -1.5), v(0.55, 2.4, 0.55), STONE);
    f.limb(
        FLAGSTAFF,
        FLAGSTAFF + Vec3::Y * 5.6,
        [0.10, 0.06],
        DARK_WOOD,
    );
    // The barrier, half raised.
    let post = v(2.5, 0.0, 2.1);
    f.limb(post, post + Vec3::Y * 1.3, [0.13, 0.11], WOOD);
    for i in 0..4 {
        let along = |part: f32| post + v(-3.2 * part, 1.1 + 1.5 * part, 0.0);
        let (from, to) = (along(i as f32 / 4.0), along((i + 1) as f32 / 4.0));
        let color = if i % 2 == 0 { PLASTER } else { DARK_WOOD };
        f.limb(from, to, [0.07, 0.07], color);
    }
    barrel(f, v(-1.7, 0.0, 0.1));
    barrel(f, v(-2.0, 0.0, -0.7));
}

/// What hangs on an outpost's staff when a side has it.
pub fn outpost_flag(side: Faction) -> Mesh {
    let mut f = Builder::default();
    match side {
        Faction::HollowCourt => green_banner(&mut f, FLAGSTAFF, 5.6),
        _ => teal_banner(&mut f, FLAGSTAFF, 5.6),
    }
    f.build()
}

/// Hide tents around a fire, behind sharpened stakes.
fn reaver_camp(f: &mut Builder) {
    let hide = v(0.230, 0.150, 0.085);
    for (x, z, size, turn) in [
        (-1.9, -1.7, 1.15, 0.6),
        (1.9, -1.8, 1.0, -0.6),
        (0.0, -2.2, 0.9, 0.0),
    ] {
        let (foot, turn) = (v(x, 0.0, z), Quat::from_rotation_y(turn));
        let top = foot + Vec3::Y * 3.0 * size;
        f.limb(foot, top, [1.35 * size, 0.10], hide * (0.8 + 0.2 * size));
        for pole in around(5) {
            let out = turn * pole;
            f.limb(
                top - out * 0.12,
                top + out * 0.35 + Vec3::Y * 0.6,
                [0.04, 0.03],
                WOOD,
            );
        }
        let front = foot + turn * v(0.0, 0.0, 1.12 * size);
        f.blob(
            front + Vec3::Y * 0.6,
            v(0.38, 0.85, 0.26) * size,
            turn,
            DARK,
        );
    }
    // The fire.
    let fire = v(0.0, 0.0, 0.9);
    for out in around(7) {
        f.blob(fire + out * 0.6, v(0.20, 0.16, 0.20), Quat::IDENTITY, STONE);
        f.limb(
            fire + out * 0.4,
            fire + Vec3::Y * 0.5,
            [0.07, 0.05],
            DARK_WOOD,
        );
    }
    crate::soldiers::flame(f, fire + Vec3::Y * 0.5, 0.38);
    // Stakes that lean outwards, with a way in at the front.
    for side in [-1.0, 1.0] {
        for i in 0..8 {
            let foot = v(side * 3.4, -0.4, -3.2 + i as f32 * 0.9);
            f.limb(foot, foot + v(side * 0.45, 2.1, 0.0), [0.13, 0.02], WOOD);
        }
        for i in 0..2 {
            let foot = v(side * (3.0 - i as f32 * 0.9), -0.4, 3.4);
            f.limb(foot, foot + v(0.0, 2.1, 0.45), [0.13, 0.02], WOOD);
        }
        let skull = v(side * 1.3, 2.5, 3.2);
        f.limb(v(side * 1.3, -0.3, 3.2), skull, [0.09, 0.07], DARK_WOOD);
        f.blob(skull, v(0.20, 0.24, 0.24), Quat::IDENTITY, BONE);
    }
}

/// A chest heaped with coins.
pub fn chest() -> Mesh {
    let mut f = Builder::default();
    let gold = v(0.780, 0.480, 0.070);
    stand(&mut f, Vec3::ZERO, v(1.15, 0.55, 0.70), WOOD);
    for x in [-0.42, 0.42] {
        stand(&mut f, v(x, 0.0, 0.0), v(0.10, 0.58, 0.74), IRON);
    }
    f.blob(v(0.0, 0.55, 0.0), v(0.50, 0.17, 0.28), Quat::IDENTITY, gold);
    // The lid, thrown back.
    let lean = Quat::from_rotation_x(-1.15);
    f.block(v(0.0, 0.85, -0.42), v(0.575, 0.06, 0.34), lean, WOOD);
    for (x, z) in [(-0.8, 0.3), (0.7, 0.5), (0.2, 0.65)] {
        f.blob(v(x, 0.04, z), v(0.13, 0.05, 0.13), Quat::IDENTITY, gold);
    }
    f.build()
}

/// Walls with walkways, a round tower at each corner, a gatehouse and a keep.
/// From the ground at the front up to the wall behind.
fn stairs(f: &mut Builder) {
    const STEPS: usize = 12;
    const TOP: f32 = 3.6;
    let deep = 4.0 / STEPS as f32;
    for i in 0..STEPS {
        let height = TOP * (i + 1) as f32 / STEPS as f32;
        let z = 2.0 - deep * (i as f32 + 0.5);
        let color = if i % 2 == 0 {
            PALE_STONE
        } else {
            PALE_STONE * 0.88
        };
        let size = v(3.3, FOOTING + height, deep);
        stand(f, v(0.0, -FOOTING, z), size, color);
        for side in [-1.0, 1.0] {
            let size = v(0.3, FOOTING + height + 0.45, deep);
            stand(f, v(side * 1.8, -FOOTING, z), size, STONE);
        }
    }
}

/// As high as the walls on both sides of it, which reach to its towers.
fn gate(f: &mut Builder) {
    for side in [-1.0, 1.0] {
        tower(f, v(side * 2.45, 0.0, 0.0), 0.8, 4.4);
        // Fills the corners up to the walls.
        let foot = v(side * 2.6, -FOOTING, 0.0);
        stand(f, foot, v(0.8, FOOTING + 3.6, 1.7), STONE);
    }
    stand(f, v(0.0, 2.9, 0.0), v(4.2, 1.5, 1.8), STONE);
    stand(f, v(0.0, 2.75, 0.0), v(4.0, 0.2, 2.0), PALE_STONE);
    stand(f, v(0.0, 4.4, 0.0), v(4.3, 0.18, 2.1), PALE_STONE);
    for z in [-0.9, 0.9] {
        for i in 0..4 {
            let x = -1.35 + 0.9 * i as f32;
            stand(f, v(x, 4.58, z), v(0.5, 0.6, 0.26), PALE_STONE);
        }
    }
}

/// The height of a grille.
pub const GRILLE: f32 = 2.85;

/// What closes a gate. It is drawn up into it.
pub fn grille() -> Mesh {
    let mut f = Builder::default();
    for i in 0..9 {
        let x = -1.6 + 0.4 * i as f32;
        f.limb(v(x, 0.0, 0.0), v(x, GRILLE, 0.0), [0.03, 0.07], IRON);
    }
    for i in 0..5 {
        stand(
            &mut f,
            v(0.0, 0.35 + 0.6 * i as f32, 0.0),
            v(3.5, 0.12, 0.12),
            DARK_WOOD,
        );
    }
    f.build()
}

fn bridgehold(f: &mut Builder) {
    const HALF: f32 = 6.5;
    const WALL: f32 = 3.4;
    stand(
        f,
        Vec3::Y * -FOOTING,
        v(14.0, FOOTING + 0.18, 14.0),
        STONE * 0.72,
    );
    for turn in 0..4 {
        let turn = Quat::from_rotation_y(turn as f32 * TAU / 4.0);
        let is_front = turn == Quat::IDENTITY;
        let parts: &[(f32, f32)] = if is_front {
            &[(-4.1, 4.8), (4.1, 4.8)]
        } else {
            &[(0.0, 13.0)]
        };
        for &(middle, length) in parts {
            let mut part = |at: Vec3, size: Vec3, color: Vec3| {
                f.block(turn * at, size / 2.0, turn, color);
            };
            let height = WALL + FOOTING;
            part(
                v(middle, (WALL - FOOTING) / 2.0, HALF),
                v(length, height, 1.1),
                STONE,
            );
            part(
                v(middle, WALL + 0.08, HALF),
                v(length, 0.18, 1.35),
                PALE_STONE,
            );
            let teeth = (length / 1.05).round() as i32;
            for i in 0..teeth {
                let along = middle + length * ((i as f32 + 0.5) / teeth as f32 - 0.5);
                part(
                    v(along, WALL + 0.5, HALF + 0.5),
                    v(0.56, 0.72, 0.3),
                    PALE_STONE,
                );
            }
        }
    }
    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        tower(f, v(x * HALF, 0.0, z * HALF), 1.25, 4.6);
    }
    // The gatehouse, with a drawn-up grille.
    for side in [-1.0, 1.0] {
        tower(f, v(side * 1.75, 0.0, HALF + 0.25), 0.8, 4.3);
    }
    stand(f, v(0.0, 3.0, HALF + 0.1), v(2.9, 1.7, 1.5), STONE);
    stand(f, v(0.0, 4.7, HALF + 0.1), v(3.2, 0.2, 1.8), PALE_STONE);
    stand(f, v(0.0, 0.0, HALF - 0.2), v(2.4, 3.0, 0.3), DARK);
    for i in 0..5 {
        let x = -0.8 + 0.4 * i as f32;
        f.limb(
            v(x, 1.9, HALF + 0.5),
            v(x, 3.0, HALF + 0.5),
            [0.05, 0.05],
            IRON,
        );
    }
    // The keep.
    house(f, v(0.0, 0.1, -1.9), v(6.4, 5.6, 5.0), 2.9);
    tower(f, v(-3.3, 0.0, -3.9), 1.15, 8.2);
    door(f, v(0.0, 0.1, 0.65), 1.3, 2.1);
    for x in [-2.0, 2.0] {
        for y in [1.3, 3.7] {
            stand(f, v(x, y, 0.62), v(0.55, 1.0, 0.1), DARK);
        }
    }
    teal_banner(f, v(3.3, 0.0, 2.4), 6.4);
    teal_banner(f, v(-3.6, 0.0, 2.4), 6.4);
    for at in [v(4.4, 0.18, -4.6), v(5.0, 0.18, -4.1), v(4.9, 0.18, 3.6)] {
        barrel(f, at);
    }
}

/// A windmill beside a cottage, with strips of ripe grain.
fn millstead(f: &mut Builder) {
    let mill = v(-1.7, 0.0, -1.5);
    f.limb(
        mill - Vec3::Y * FOOTING,
        mill + Vec3::Y * 0.9,
        [1.55, 1.45],
        STONE,
    );
    f.limb(
        mill + Vec3::Y * 0.9,
        mill + Vec3::Y * 4.4,
        [1.35, 0.95],
        PLASTER,
    );
    f.limb(
        mill + Vec3::Y * 4.4,
        mill + Vec3::Y * 5.7,
        [1.15, 0.06],
        SLATE,
    );
    door(f, mill + v(0.0, 0.0, 1.42), 0.7, 1.5);
    let hub = mill + v(0.0, 4.1, 1.35);
    f.limb(
        hub - Vec3::Z * 0.9,
        hub + Vec3::Z * 0.2,
        [0.13, 0.13],
        DARK_WOOD,
    );
    for i in 0..4 {
        let turn = Quat::from_rotation_z(0.42 + i as f32 * TAU / 4.0);
        let out = turn * Vec3::Y;
        f.limb(hub, hub + out * 2.9, [0.07, 0.04], DARK_WOOD);
        f.block(
            hub + turn * v(0.32, 1.75, 0.0),
            v(0.3, 1.05, 0.02),
            turn,
            PLASTER * 1.15,
        );
        for rung in 0..5 {
            let at = hub + out * (0.8 + 0.48 * rung as f32);
            f.limb(at, at + turn * Vec3::X * 0.64, [0.025, 0.025], WOOD);
        }
    }
    house(f, v(2.0, 0.0, -2.0), v(3.0, 1.9, 2.6), 1.4);
    door(f, v(2.0, 0.0, -0.66), 0.8, 1.5);
    stand(f, v(2.9, 2.2, -2.5), v(0.5, 1.9, 0.5), STONE);
    for row in 0..5 {
        let z = 0.95 + 0.62 * row as f32;
        stand(f, v(0.0, -0.7, z), v(6.6, 0.76, 0.4), ROOT * 1.5);
        for i in 0..22 {
            let x = -3.15 + 0.3 * i as f32;
            let lean = ((i * 7 + row * 3) % 5) as f32 * 0.03 - 0.06;
            let foot = v(x, 0.0, z + lean);
            f.limb(foot, foot + v(lean, 0.72, 0.0), [0.03, 0.075], STRAW);
        }
    }
}

/// A long hall with racks of swords and pikes in front.
fn muster_hall(f: &mut Builder) {
    house(f, v(0.0, 0.0, -1.0), v(8.4, 2.9, 4.6), 2.4);
    // A porch over the doors.
    f.gable(v(0.0, 2.5, 1.6), v(1.5, 1.0, 1.0), SLATE, PLASTER);
    for x in [-1.25, 1.25] {
        stand(f, v(x, -0.6, 2.3), v(0.2, 3.1, 0.2), DARK_WOOD);
    }
    door(f, v(0.0, 0.0, 1.38), 1.7, 2.2);
    for x in [-3.0, 3.0] {
        stand(f, v(x, 1.0, 1.34), v(0.7, 0.9, 0.08), DARK);
        // Round shields on the wall.
        let shield = v(x * 0.68, 1.75, 1.42);
        f.limb(shield, shield + Vec3::Z * 0.07, [0.36, 0.33], TEAL);
        f.blob(
            shield + Vec3::Z * 0.07,
            v(0.33, 0.33, 0.04),
            Quat::IDENTITY,
            PLASTER,
        );
        f.blob(
            shield + Vec3::Z * 0.1,
            v(0.11, 0.11, 0.08),
            Quat::IDENTITY,
            IRON,
        );
    }
    for side in [-1.0, 1.0] {
        let rack = v(side * 3.2, 0.0, 2.9);
        f.limb(
            rack + v(-1.0, 0.9, 0.0),
            rack + v(1.0, 0.9, 0.0),
            [0.06, 0.06],
            WOOD,
        );
        for end in [-1.0, 1.0] {
            f.limb(
                rack + v(end, -0.6, 0.0),
                rack + v(end, 1.1, 0.0),
                [0.08, 0.07],
                WOOD,
            );
        }
        for i in 0..6 {
            let foot = rack + v(-0.8 + 0.32 * i as f32, 0.0, 0.28);
            let top = foot + v(0.0, 2.4, -0.42);
            f.limb(foot, top, [0.03, 0.025], DARK_WOOD);
            f.limb(top, top + v(0.0, 0.35, -0.05), [0.06, 0.0], IRON * 3.0);
        }
    }
    teal_banner(f, v(-4.5, 0.0, 2.0), 5.2);
}

/// An open shed for the archers, and targets to shoot at.
fn weir_range(f: &mut Builder) {
    house(f, v(-2.4, 0.0, -2.0), v(4.0, 2.3, 2.8), 1.7);
    door(f, v(-2.4, 0.0, -0.56), 1.0, 1.8);
    for x in [0.2, 4.3] {
        for z in [-3.2, -1.2] {
            stand(f, v(x, -0.8, z), v(0.18, 3.0, 0.18), DARK_WOOD);
        }
    }
    f.gable(v(2.25, 2.15, -2.2), v(2.4, 0.9, 1.4), SLATE, WOOD);
    for i in 0..3 {
        let foot = v(1.0 + 1.3 * i as f32, 0.0, -2.9);
        let target = foot + v(0.0, 1.35, 0.12);
        for side in [-0.42, 0.42] {
            f.limb(
                foot + v(side, -0.4, 0.35),
                foot + v(side * 0.4, 2.0, 0.0),
                [0.05, 0.04],
                WOOD,
            );
        }
        for (radius, color, forward) in [
            (0.66, STRAW, 0.00),
            (0.47, PLASTER * 1.3, 0.10),
            (0.30, TEAL * 1.6, 0.14),
            (0.12, STRAW * 1.4, 0.18),
        ] {
            let center = target + Vec3::Z * forward;
            f.blob(center, v(radius, radius, 0.09), Quat::IDENTITY, color);
        }
        let shaft = target + v(0.12, 0.1, 0.18);
        f.limb(shaft, shaft + v(0.05, 0.12, 0.75), [0.018, 0.018], WOOD);
    }
    fence(f, v(-4.6, 0.0, 3.4), v(-1.0, 0.0, 3.4));
    fence(f, v(1.0, 0.0, 3.4), v(4.6, 0.0, 3.4));
    fence(f, v(4.6, 0.0, 3.4), v(4.6, 0.0, -0.8));
    for at in [v(-3.9, 0.0, 0.4), v(-3.2, 0.0, 0.7)] {
        barrel(f, at);
        for i in 0..5 {
            let lean = v(0.06 * (i as f32 - 2.0), 1.35, 0.05);
            f.limb(at + Vec3::Y * 0.5, at + lean, [0.02, 0.02], WOOD);
        }
    }
    teal_banner(f, v(-4.6, 0.0, 1.4), 4.8);
}

/// A long barn with stalls, and a yard.
fn ford_stables(f: &mut Builder) {
    house(f, v(0.0, 0.0, -1.9), v(10.6, 2.6, 3.2), 1.9);
    for i in 0..5 {
        let x = -4.0 + 2.0 * i as f32;
        door(f, v(x, 0.0, -0.26), 1.25, 1.9);
        // The lower half of a stall door.
        stand(f, v(x, 0.0, -0.14), v(1.15, 0.95, 0.08), WOOD);
    }
    f.gable(v(0.0, 3.9, -1.9), v(0.8, 0.8, 0.9), SLATE, PLASTER);
    fence(f, v(-5.5, 0.0, 3.4), v(-1.2, 0.0, 3.4));
    fence(f, v(1.2, 0.0, 3.4), v(5.5, 0.0, 3.4));
    for x in [-5.5, 5.5] {
        fence(f, v(x, 0.0, 3.4), v(x, 0.0, 0.0));
    }
    hay(f, v(4.3, 0.0, 1.1), 1.0);
    hay(f, v(3.4, 0.0, 0.7), 0.7);
    // A trough of water.
    stand(f, v(-3.4, -0.3, 1.9), v(2.2, 0.8, 0.7), DARK_WOOD);
    stand(
        f,
        v(-3.4, 0.46, 1.9),
        v(2.0, 0.06, 0.5),
        v(0.05, 0.13, 0.16),
    );
    teal_banner(f, v(-5.4, 0.0, -0.1), 5.0);
}

/// A stone smithy with a water wheel, a tall chimney and an open hearth.
fn hammer_mill(f: &mut Builder) {
    let body = v(-0.5, 0.0, -1.0);
    stand(
        f,
        body - Vec3::Y * FOOTING,
        v(5.2, FOOTING + 2.4, 3.2),
        STONE,
    );
    f.gable(body + Vec3::Y * 2.4, v(2.9, 1.6, 2.0), SLATE, STONE);
    stand(f, v(-2.3, 0.0, -1.9), v(1.1, 6.2, 1.1), STONE * 0.85);
    stand(f, v(-2.3, 6.2, -1.9), v(1.35, 0.3, 1.35), PALE_STONE);
    stand(f, v(-2.3, 6.5, -1.9), v(0.7, 0.06, 0.7), AMBER * 0.6);
    // The hearth, open to the front.
    stand(f, v(-1.5, 0.0, 0.62), v(1.7, 1.7, 0.1), DARK);
    stand(f, v(-1.5, 0.3, 0.66), v(1.1, 0.5, 0.1), AMBER);
    door(f, v(0.9, 0.0, 0.62), 1.0, 1.8);
    // An anvil on a block.
    stand(f, v(-1.4, -0.3, 1.9), v(0.5, 0.85, 0.5), DARK_WOOD);
    stand(f, v(-1.4, 0.55, 1.9), v(0.8, 0.22, 0.28), IRON);
    f.limb(v(-1.0, 0.68, 1.9), v(-0.6, 0.7, 1.9), [0.11, 0.02], IRON);
    // The wheel, on the right.
    let axle = v(2.75, 1.05, -1.0);
    f.limb(
        axle - Vec3::X * 0.8,
        axle + Vec3::X * 0.55,
        [0.12, 0.12],
        DARK_WOOD,
    );
    let spokes: Vec<Vec3> = (0..10)
        .map(|i| {
            let angle = i as f32 / 10.0 * TAU;
            v(0.0, angle.cos(), angle.sin())
        })
        .collect();
    for (i, &out) in spokes.iter().enumerate() {
        let next = spokes[(i + 1) % spokes.len()];
        for x in [-0.3, 0.3] {
            let hub = axle + Vec3::X * x;
            f.limb(hub, hub + out * 1.5, [0.05, 0.05], WOOD);
            f.limb(hub + out * 1.5, hub + next * 1.5, [0.07, 0.07], WOOD);
        }
        let turn = Quat::from_rotation_arc(Vec3::Y, out);
        f.block(axle + out * 1.6, v(0.38, 0.2, 0.03), turn, DARK_WOOD);
    }
    for at in [v(0.4, 0.0, 2.2), v(1.1, 0.0, 2.0)] {
        barrel(f, at);
    }
    teal_banner(f, v(-3.5, 0.0, 1.6), 4.6);
}

/// A root that arches out of the ground and back into it.
fn arch(f: &mut Builder, from: Vec3, to: Vec3, height: f32, thickness: f32, color: Vec3) {
    let point = |t: f32| from.lerp(to, t) + Vec3::Y * height * (t * TAU / 2.0).sin();
    let steps = 6;
    for i in 0..steps {
        let (a, b) = (i as f32 / steps as f32, (i + 1) as f32 / steps as f32);
        let thick = |t: f32| thickness * (1.0 - 0.35 * t);
        f.limb(point(a), point(b), [thick(a), thick(b)], color);
    }
}

/// A hollow mound of roots, grown over with moss, with a lit way in.
fn mound(f: &mut Builder, at: Vec3, out: Vec3, size: f32) {
    f.blob(
        at + Vec3::Y * 0.1,
        v(1.75, 1.6, 1.75) * size,
        Quat::IDENTITY,
        ROOT * 0.8,
    );
    for (i, side) in around(8).enumerate() {
        let foot = at + side * 2.0 * size - Vec3::Y * 0.4;
        let top = at + side.cross(Vec3::Y) * 0.2 + Vec3::Y * 1.75 * size;
        arch(f, foot, top, 0.55 * size, 0.17 * size, BARK);
        if i % 2 == 0 {
            let tuft = at + side * 1.05 * size + Vec3::Y * 1.25 * size;
            f.blob(tuft, v(0.75, 0.4, 0.75) * size, Quat::IDENTITY, MOSS);
        }
    }
    f.blob(
        at + Vec3::Y * 1.65 * size,
        v(0.9, 0.4, 0.9) * size,
        Quat::IDENTITY,
        MOSS,
    );
    way_in(f, at + out * 1.45 * size, out, size);
}

fn way_in(f: &mut Builder, at: Vec3, out: Vec3, size: f32) {
    let mouth = at + Vec3::Y * 0.5 * size;
    f.blob(mouth, v(0.55, 0.8, 0.55) * size, Quat::IDENTITY, DARK);
    let side = out.cross(Vec3::Y) * 0.7 * size;
    for side in [side, -side] {
        let foot = at + side + out * 0.25;
        arch(
            f,
            foot - Vec3::Y * 0.3,
            at + out * 0.3 + Vec3::Y * 1.45 * size,
            0.2,
            0.13 * size,
            BARK,
        );
        f.blob(
            mouth + side + out * 0.4 + Vec3::Y * 0.4,
            Vec3::splat(0.1),
            Quat::IDENTITY,
            AMBER,
        );
    }
}

/// Marks where new battalions go.
pub fn rally_flag() -> Mesh {
    let mut f = Builder::default();
    banner(&mut f, Vec3::ZERO, 3.6, v(0.62, 0.40, 0.06), PLASTER, WOOD);
    f.build()
}

fn green_banner(f: &mut Builder, at: Vec3, height: f32) {
    banner(f, at, height, v(0.085, 0.120, 0.024), AMBER, BONE);
}

/// A bent spike.
fn thorn(f: &mut Builder, foot: Vec3, tip: Vec3, thickness: f32, color: Vec3) {
    let middle = foot.lerp(tip, 0.5) + Vec3::Y * (tip - foot).length() * 0.12;
    f.limb(foot, middle, [thickness, thickness * 0.65], color);
    f.limb(middle, tip, [thickness * 0.65, 0.0], color);
}

/// A clump of pointed leaves.
fn foliage(f: &mut Builder, at: Vec3, size: f32, color: Vec3) {
    f.blob(at, v(0.62, 0.42, 0.62) * size, Quat::IDENTITY, color * 0.55);
    const LEAVES: usize = 110;
    let coarse = std::mem::replace(&mut f.coarse, true);
    for i in 0..LEAVES {
        // Evenly spread over a ball.
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / LEAVES as f32;
        let angle = i as f32 * 2.399_963;
        let ring = (1.0 - y * y).sqrt();
        let out = v(ring * angle.cos(), y * 0.62, ring * angle.sin());
        let from = at + out * 0.35 * size;
        let to = at + out * (0.9 + 0.2 * (i % 3) as f32) * size - Vec3::Y * 0.18 * size;
        let light = 0.8 + 0.35 * (y + 1.0) / 2.0 + 0.1 * (i % 4) as f32;
        f.limb(from, to, [0.10 * size, 0.0], color * light);
    }
    f.coarse = coarse;
}

/// The stump of a giant tree that still grows, inside a ring of thorns.
fn heartwood(f: &mut Builder) {
    let up = |y: f32| Vec3::Y * y;
    f.limb(up(-FOOTING), up(1.6), [4.6, 3.3], ROOT);
    f.limb(up(1.6), up(5.4), [3.3, 2.7], ROOT * 1.1);
    f.limb(up(5.4), up(8.2), [2.7, 3.0], ROOT * 1.15);
    // Ridges of bark that spread out into roots.
    for (i, out) in around(13).enumerate() {
        let wave = (i * 5 % 4) as f32 * 0.35;
        let across = out.cross(Vec3::Y);
        f.limb(
            out * 3.1 + up(1.3),
            out * 2.85 + across * 0.2 + up(8.6 + wave),
            [0.55, 0.30],
            BARK,
        );
        let tip = out * (6.3 + wave) + across * (wave - 0.4) - up(0.5);
        arch(f, out * 2.9 + up(1.7), tip, 0.7, 0.62, BARK);
        // Broken wood along the rim.
        let rim = out * 2.75 + up(8.1);
        thorn(
            f,
            rim,
            rim + out * 0.4 + up(1.3 + wave * 1.6),
            0.36,
            BARK * 1.2,
        );
    }
    // New growth from the top.
    for (i, out) in around(5).enumerate() {
        let from = out * 1.3 + up(8.0);
        let to = out * 3.1 + up(11.2 + (i % 3) as f32 * 0.8);
        arch(f, from, to, 0.5, 0.36, BARK);
        for (side, size) in [
            (v(0.0, 0.3, 0.0), 1.7),
            (v(1.2, -0.3, 0.8), 1.2),
            (v(-1.0, -0.1, -1.1), 1.3),
        ] {
            foliage(f, to + side, size, MOSS * (0.9 + 0.12 * i as f32));
        }
    }
    f.blob(up(8.3), v(2.5, 0.4, 2.5), Quat::IDENTITY, AMBER * 0.55);
    // The gate, with light in the cracks around it.
    way_in(f, v(0.0, 0.0, 3.3), Vec3::Z, 2.0);
    for (x, y, tall) in [
        (-1.5, 4.6, 0.7),
        (1.35, 5.1, 0.8),
        (0.2, 6.3, 0.6),
        (-0.7, 5.6, 0.45),
    ] {
        let depth = (3.05_f32.powi(2) - x * x).sqrt();
        f.blob(
            v(x, y, depth),
            v(0.17, tall, 0.14),
            Quat::from_rotation_z(x * 0.18),
            AMBER,
        );
    }
    // Thorns all around but at the front.
    for (i, out) in around(26).enumerate() {
        if out.z > 0.9 {
            continue;
        }
        let foot = out * 6.9 - up(0.6);
        let tip = out * 7.7 + out.cross(Vec3::Y) * 0.7 + up(2.2 + (i * 3 % 5) as f32 * 0.25);
        thorn(f, foot, tip, 0.26, BARK);
    }
    for side in [-1.0, 1.0] {
        green_banner(f, v(side * 3.4 - 0.5, 0.0, 6.2), 5.6);
    }
    for out in around(9) {
        f.blob(
            out * 4.7 + up(0.05),
            v(1.0, 0.35, 0.8),
            Quat::IDENTITY,
            MOSS,
        );
    }
}

/// A shaft between roots, where they dig up amber.
fn rootdelve(f: &mut Builder) {
    for (i, out) in around(9).enumerate() {
        let stone = out * 2.5 - Vec3::Y * 0.1;
        f.blob(
            stone,
            v(0.95, 0.6, 0.8),
            Quat::from_rotation_y(i as f32),
            ROOT * 1.3,
        );
    }
    f.blob(Vec3::Y * 0.12, v(2.1, 0.16, 2.1), Quat::IDENTITY, DARK);
    for turn in [0.4, 1.45, 2.5] {
        let out = v(f32::cos(turn), 0.0, f32::sin(turn));
        arch(
            f,
            out * 3.1 - Vec3::Y * 0.4,
            out * -3.1 - Vec3::Y * 0.4,
            3.9,
            0.34,
            BARK,
        );
        f.blob(
            out * 1.4 + Vec3::Y * 3.05,
            v(0.8, 0.36, 0.7),
            Quat::IDENTITY,
            MOSS,
        );
    }
    // A basket on a rope.
    f.limb(Vec3::Y * 3.4, Vec3::Y * 1.3, [0.03, 0.03], STRAW * 0.6);
    f.limb(Vec3::Y * 0.8, Vec3::Y * 1.3, [0.32, 0.46], WOOD);
    f.blob(Vec3::Y * 1.32, v(0.38, 0.2, 0.38), Quat::IDENTITY, AMBER);
    // What they have dug up.
    for (at, size) in [
        (v(2.5, 0.0, 2.5), 0.75),
        (v(-2.7, 0.0, 2.3), 0.55),
        (v(1.7, 0.0, 3.1), 0.45),
    ] {
        f.blob(at, v(1.0, 0.7, 1.0) * size, Quat::IDENTITY, ROOT);
        crystals(f, at + Vec3::Y * 0.3 * size, size);
    }
}

/// A mound over the dead, with standing stones and a pair of antlers on top.
fn barrow(f: &mut Builder) {
    f.blob(
        Vec3::Y * 0.1,
        v(1.95, 1.25, 1.95),
        Quat::IDENTITY,
        MOSS * 1.1,
    );
    f.blob(
        v(0.0, 0.45, 1.35),
        v(0.55, 0.60, 0.50),
        Quat::IDENTITY,
        DARK,
    );
    for side in [-1.0, 1.0] {
        let foot = v(0.62 * side, 0.0, 1.65);
        f.limb(foot, foot + Vec3::Y * 1.15, [0.20, 0.16], STONE);
        let points = [
            v(0.08, 1.2, 0.0),
            v(0.45, 1.9, 0.05),
            v(0.85, 2.5, 0.0),
            v(0.80, 3.1, -0.1),
        ]
        .map(|at| v(at.x * side, at.y, at.z));
        for pair in points.windows(2) {
            f.limb(pair[0], pair[1], [0.09, 0.07], BONE);
        }
        for (from, out) in [(1, v(0.1, 0.55, 0.30)), (2, v(0.45, 0.35, 0.1))] {
            let tip = points[from] + v(out.x * side, out.y, out.z);
            f.limb(points[from], tip, [0.06, 0.01], BONE);
        }
    }
    f.limb(v(-0.8, 1.2, 1.65), v(0.8, 1.2, 1.65), [0.17, 0.17], STONE);
    f.blob(v(0.0, 0.55, 1.62), Vec3::splat(0.14), Quat::IDENTITY, AMBER);
}

fn crystals(f: &mut Builder, at: Vec3, size: f32) {
    f.limb(at, at + v(0.1, 1.2, 0.0) * size, [0.24 * size, 0.0], AMBER);
    for out in around(5) {
        f.limb(
            at,
            at + (out * 0.55 + Vec3::Y * 0.75) * size,
            [0.17 * size, 0.0],
            AMBER * 0.85,
        );
    }
}

/// A heap of burrows.
fn moss_warren(f: &mut Builder) {
    f.blob(
        v(0.0, -0.2, -0.8),
        v(3.6, 1.5, 2.9),
        Quat::IDENTITY,
        ROOT * 0.8,
    );
    mound(f, v(0.0, 0.9, -1.4), Vec3::Z, 1.25);
    mound(f, v(-2.1, 0.0, 0.6), v(-0.35, 0.0, 0.94), 0.85);
    mound(f, v(2.1, 0.0, 0.8), v(0.35, 0.0, 0.94), 0.8);
    for out in around(12) {
        let foot = out * 3.6 - Vec3::Y * 0.4;
        if out.z < 0.6 {
            thorn(f, foot, foot + out * 0.3 + Vec3::Y * 1.5, 0.15, BARK);
        }
    }
    green_banner(f, v(-0.4, 0.0, 2.8), 4.8);
}

/// A pit inside a crown of great thorns.
fn thorn_hollow(f: &mut Builder) {
    f.blob(Vec3::Y * 0.06, v(2.5, 0.2, 2.5), Quat::IDENTITY, DARK);
    f.blob(
        Vec3::Y * 0.12,
        v(1.0, 0.2, 1.0),
        Quat::IDENTITY,
        AMBER * 0.4,
    );
    for (i, out) in around(15).enumerate() {
        let across = out.cross(Vec3::Y);
        f.blob(out * 2.75, v(0.85, 0.75, 0.85), Quat::IDENTITY, ROOT * 1.1);
        if out.z > 0.85 {
            continue;
        }
        let foot = out * 3.0 - Vec3::Y * 0.4;
        let reach = 3.4 + (i * 4 % 5) as f32 * 0.45;
        thorn(
            f,
            foot,
            out * 1.5 + across * 0.5 + Vec3::Y * reach,
            0.40,
            BARK,
        );
        thorn(
            f,
            foot + across * 0.5,
            out * 4.0 + across + Vec3::Y * 1.5,
            0.20,
            BARK * 1.2,
        );
        if i % 3 == 0 {
            f.blob(
                out * 2.8 + Vec3::Y * 0.8,
                v(0.7, 0.35, 0.7),
                Quat::IDENTITY,
                MOSS,
            );
        }
    }
    for side in [-1.0, 1.0] {
        let lamp = v(side * 1.3, 0.0, 3.2);
        f.limb(
            lamp - Vec3::Y * 0.4,
            lamp + Vec3::Y * 1.7,
            [0.12, 0.08],
            BONE,
        );
        f.blob(
            lamp + Vec3::Y * 1.8,
            Vec3::splat(0.17),
            Quat::IDENTITY,
            AMBER,
        );
    }
}

/// One side of a pair of antlers.
fn antler(f: &mut Builder, foot: Vec3, side: Vec3, size: f32) {
    let mut at = foot;
    for i in 0..5 {
        let t = i as f32 / 4.0;
        let next = at + (side * (0.75 - 0.95 * t) + Vec3::Y * 0.95) * size;
        let thick = |t: f32| 0.23 * size * (1.0 - 0.72 * t);
        f.limb(at, next, [thick(t), thick(t + 0.2)], BONE);
        if i > 0 {
            let tine =
                next + (Vec3::Z * 0.7 - side * 0.15 + Vec3::Y * 0.55) * size * (1.0 - 0.3 * t);
            f.limb(next, tine, [0.12 * size, 0.0], BONE);
        }
        at = next;
    }
}

/// A ring of standing roots under great antlers, where the stags are tamed.
fn stag_ring(f: &mut Builder) {
    for (i, out) in around(14).enumerate() {
        if out.z > 0.85 {
            continue;
        }
        let foot = out * 4.3 - Vec3::Y * 0.5;
        let height = 2.0 + (i * 3 % 4) as f32 * 0.2;
        f.limb(foot, foot + Vec3::Y * (height + 0.5), [0.32, 0.22], BARK);
        f.blob(
            foot + Vec3::Y * (height + 0.5),
            v(0.42, 0.24, 0.42),
            Quat::IDENTITY,
            MOSS,
        );
    }
    for height in [0.7, 1.4] {
        let ring: Vec<Vec3> = around(14).map(|out| out * 4.3 + Vec3::Y * height).collect();
        for pair in ring.windows(2).skip(1) {
            f.limb(pair[0], pair[1], [0.09, 0.09], ROOT * 1.5);
        }
    }
    for side in [-1.0, 1.0] {
        let foot = v(side * 1.6, -0.4, 4.2);
        f.limb(foot, foot + Vec3::Y * 1.8, [0.34, 0.26], BARK);
        antler(f, foot + Vec3::Y * 1.7, Vec3::X * side, 0.95);
    }
    mound(f, v(0.0, 0.0, -2.0), Vec3::Z, 1.15);
    hay(f, v(2.4, 0.0, 0.2), 0.8);
    f.blob(
        v(-2.4, 0.05, 0.6),
        v(1.1, 0.12, 0.8),
        Quat::IDENTITY,
        v(0.05, 0.13, 0.16),
    );
    for out in around(9) {
        f.blob(
            v(-2.4, 0.0, 0.6) + out * v(1.15, 0.0, 0.85),
            v(0.24, 0.16, 0.24),
            Quat::IDENTITY,
            STONE,
        );
    }
}

/// A great mound, split open by the amber inside.
fn ember_hoard(f: &mut Builder) {
    f.blob(
        v(0.0, -0.1, -0.6),
        v(4.1, 3.0, 3.6),
        Quat::IDENTITY,
        ROOT * 0.8,
    );
    for (i, out) in around(11).enumerate() {
        let foot = v(0.0, 0.0, -0.4) + out * 4.3 - Vec3::Y * 0.4;
        let top = v(0.0, 3.0, -0.6) + out * 0.7;
        arch(f, foot, top, 1.1, 0.36, BARK);
        if i % 2 == 1 {
            let tuft = v(0.0, 2.1, -0.6) + out * 2.6;
            f.blob(tuft, v(1.1, 0.5, 1.0), Quat::IDENTITY, MOSS);
        }
    }
    crystals(f, v(0.0, 2.5, -0.6), 2.0);
    crystals(f, v(2.4, 1.6, 0.6), 1.1);
    crystals(f, v(-2.5, 1.5, 0.3), 1.2);
    way_in(f, v(0.0, 0.0, 2.7), Vec3::Z, 1.45);
    for (x, z, size) in [(-3.1, 3.4, 0.7), (3.0, 3.6, 0.6), (2.2, 4.0, 0.4)] {
        crystals(f, v(x, -0.1, z), size);
    }
    green_banner(f, v(-4.6, 0.0, 2.4), 5.0);
}

#[cfg(test)]
mod tests {
    use bevy::mesh::VertexAttributeValues;
    use cairnhold_sim::GameData;

    use super::*;

    #[test]
    fn every_building_has_a_shape_that_fits_its_site() {
        for (kind, stats) in GameData::builtin().unwrap().buildings {
            // Walls are shaped by the pieces beside them.
            if stats.wall {
                continue;
            }
            let mesh = building(&kind, &stats).unwrap_or_else(|| panic!("{kind} has no shape"));
            let Some(VertexAttributeValues::Float32x3(points)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("{kind} has no points");
            };
            let half = |cells: i32| (cells * CELL_SIZE) as f32 / 2.0 + 0.45;
            let (across, deep) = (half(stats.size.0), half(stats.size.1));
            let mut top: f32 = 0.0;
            for &[x, y, z] in points {
                top = top.max(y);
                // Only what soldiers could walk into.
                if y < 1.8 {
                    let fits = x.abs() <= across && z.abs() <= deep;
                    assert!(fits, "{kind} sticks out at {x}, {y}, {z}");
                }
            }
            assert!((2.5..16.0).contains(&top), "{kind} is {top} m high");
            assert!(points.len() < 25_000, "{kind} has {} points", points.len());
        }
    }
}
