//! Draws the camps where battalions get replacements.

use bevy::prelude::*;
use cairnhold_sim::{Faction, Fx, Haven, Map};

use crate::{Match, builder::Builder, loading::MakeWorld, terrain::drawn_height};

pub struct CampsPlugin;

impl Plugin for CampsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(MakeWorld, make_camps);
    }
}

fn make_camps(
    mut commands: Commands,
    current: Res<Match>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let material = materials.add(StandardMaterial {
        perceptual_roughness: 0.9,
        // The inside of a banner shows too.
        cull_mode: None,
        ..default()
    });
    for haven in current.0.havens() {
        let own = current.0.battalions().iter();
        let faction = own
            .filter(|battalion| battalion.owner() == haven.owner)
            .map(|battalion| battalion.stats().faction)
            .next();
        commands.spawn((
            Mesh3d(meshes.add(camp(current.0.map(), haven, faction))),
            MeshMaterial3d(material.clone()),
            Transform::from_xyz(haven.position.x.to_f32(), 0.0, -haven.position.y.to_f32()),
        ));
    }
}

/// Metres from the fire to the shelters.
const RADIUS: f32 = 7.5;

/// Away from the middle of the map, so the open side is towards the enemy. 1 is
/// south.
fn back(map: &Map, haven: &Haven) -> f32 {
    if haven.position.y < map.size().y * Fx::HALF {
        1.0
    } else {
        -1.0
    }
}

/// The directions of the shelters from the fire, east and south.
fn shelters(back: f32) -> [Vec2; 5] {
    [-2.0, -1.0, 0.0, 1.0, 2.0].map(|i: f32| {
        let angle = i * 0.62;
        Vec2::new(angle.sin(), angle.cos() * back)
    })
}

/// Shelters in a half circle around a fire, with a banner. Built in place, so that
/// each part stands on the ground.
fn camp(map: &Map, haven: &Haven, faction: Option<Faction>) -> Mesh {
    let (east, north) = (haven.position.x.to_f32(), haven.position.y.to_f32());
    let ground = |x: f32, z: f32| Vec3::new(x, drawn_height(map, east + x, north - z), z);
    let mut f = Builder::default();
    let back = back(map, haven);
    for (i, out) in shelters(back).into_iter().enumerate() {
        let at = ground(out.x * RADIUS, out.y * RADIUS);
        let size = 1.0 + 0.12 * (i * 2 % 3) as f32;
        match faction {
            Some(Faction::HollowCourt) => mound(&mut f, at, out, size),
            _ => tent(&mut f, at, out, size),
        }
    }
    fire(&mut f, ground(0.0, 0.0));
    banner(&mut f, ground(2.6, 1.2 * back), faction);
    f.build()
}

/// A round canvas tent with a teal band, open towards the fire.
fn tent(f: &mut Builder, at: Vec3, out: Vec2, size: f32) {
    let canvas = Vec3::new(0.560, 0.500, 0.370);
    let teal = Vec3::new(0.012, 0.130, 0.140);
    let wood = Vec3::new(0.210, 0.125, 0.060);
    let up = |height: f32| at + Vec3::Y * height * size;
    f.limb(up(-0.4), up(1.25), [1.75 * size, 1.55 * size], canvas);
    f.limb(up(1.25), up(1.45), [1.70 * size, 1.45 * size], teal);
    f.limb(up(1.45), up(2.95), [1.45 * size, 0.07], canvas * 0.92);
    f.limb(up(2.85), up(3.35), [0.05, 0.03], wood);
    // The way in.
    let front = Vec3::new(-out.x, 0.0, -out.y);
    let side = front.cross(Vec3::Y) * 0.34 * size;
    let door = at + front * 1.36 * size;
    f.limb(
        door,
        door + Vec3::Y * 1.2 * size,
        [0.42 * size, 0.24 * size],
        Vec3::splat(0.022),
    );
    for side in [side, -side] {
        let foot = door + front * 0.34 * size + side * 1.3;
        f.limb(
            foot,
            door + front * 0.12 * size + side * 0.3 + Vec3::Y * 1.4 * size,
            [0.05, 0.04],
            wood,
        );
    }
}

/// A hollow mound of roots, grown over with moss.
fn mound(f: &mut Builder, at: Vec3, out: Vec2, size: f32) {
    let root = Vec3::new(0.105, 0.066, 0.040);
    let moss = Vec3::new(0.075, 0.115, 0.022);
    let amber = Vec3::new(1.000, 0.420, 0.040);
    let shell = Vec3::new(1.75, 1.55, 1.75) * size;
    f.blob(at + Vec3::Y * 0.2, shell, Quat::IDENTITY, root * 0.8);
    for i in 0..7 {
        let angle = i as f32 * 0.9;
        let foot = Vec3::new(angle.cos(), 0.0, angle.sin()) * 2.15 * size;
        let knee = foot * 0.72 + Vec3::Y * 1.35 * size;
        let top = Vec3::new(-foot.z, 0.0, foot.x) * 0.12 + Vec3::Y * 2.0 * size;
        f.limb(
            at + foot - Vec3::Y * 0.3,
            at + knee,
            [0.17, 0.13],
            root * 1.4,
        );
        f.limb(at + knee, at + top, [0.13, 0.05], root * 1.4);
        let tuft = at + knee * 0.9 + Vec3::Y * 0.12;
        f.blob(
            tuft,
            Vec3::new(0.62, 0.34, 0.62) * size,
            Quat::IDENTITY,
            moss,
        );
    }
    let front = Vec3::new(-out.x, 0.0, -out.y);
    let mouth = at + front * 1.42 * size + Vec3::Y * 0.5;
    f.blob(
        mouth,
        Vec3::new(0.52, 0.72, 0.52) * size,
        Quat::IDENTITY,
        Vec3::splat(0.015),
    );
    for side in [-1.0, 1.0] {
        let lamp = mouth + front * 0.35 + front.cross(Vec3::Y) * 0.72 * side + Vec3::Y * 0.55;
        f.blob(lamp, Vec3::splat(0.09), Quat::IDENTITY, amber);
    }
}

fn fire(f: &mut Builder, at: Vec3) {
    let stone = Vec3::new(0.200, 0.190, 0.175);
    let wood = Vec3::new(0.050, 0.030, 0.020);
    let flame = Vec3::new(1.000, 0.360, 0.040);
    for i in 0..9 {
        let angle = i as f32 * 0.698;
        let out = Vec3::new(angle.cos(), 0.0, angle.sin());
        let size = Vec3::new(0.18, 0.13, 0.18) * (0.85 + 0.1 * (i * 2 % 4) as f32);
        f.blob(
            at + out * 0.75 + Vec3::Y * 0.05,
            size,
            Quat::from_rotation_y(angle),
            stone,
        );
        if i % 2 == 0 {
            f.limb(
                at + out * 0.52,
                at + out * 0.06 + Vec3::Y * 0.5,
                [0.07, 0.05],
                wood,
            );
        }
    }
    f.limb(at + Vec3::Y * 0.1, at + Vec3::Y * 0.85, [0.26, 0.01], flame);
}

/// A long banner on a pole, in the colours of the faction.
fn banner(f: &mut Builder, at: Vec3, faction: Option<Faction>) {
    let (cloth, trim, pole) = match faction {
        Some(Faction::HollowCourt) => (
            Vec3::new(0.085, 0.120, 0.024),
            Vec3::new(1.000, 0.420, 0.040),
            Vec3::new(0.520, 0.460, 0.330),
        ),
        _ => (
            Vec3::new(0.012, 0.130, 0.140),
            Vec3::new(0.620, 0.560, 0.430),
            Vec3::new(0.210, 0.125, 0.060),
        ),
    };
    let top = at + Vec3::Y * 5.4;
    f.limb(at - Vec3::Y * 0.3, top, [0.075, 0.050], pole);
    f.blob(top, Vec3::splat(0.12), Quat::IDENTITY, trim);
    let arm = top - Vec3::Y * 0.35;
    f.limb(
        arm - Vec3::X * 0.15,
        arm + Vec3::X * 1.35,
        [0.040, 0.030],
        pole,
    );
    let place = |along: f32, down: f32| {
        // It sways a little on the way down.
        arm + Vec3::new(0.10 + 1.15 * along, -down, (down * 1.7).sin() * 0.12)
    };
    let mut strip = |from: f32, to: f32, forward: f32, color: Vec3| {
        let rows = 8;
        let first = f.positions.len() as u32;
        for row in 0..=rows {
            let share = row as f32 / rows as f32;
            for along in [from, to] {
                // Two points at the bottom.
                let length = 2.9 - 0.55 * (1.0 - (along * 2.0 - 1.0).abs());
                let at = place(along, share * length) + Vec3::Z * forward;
                f.vertex(at, Vec3::Z, [0.0, 0.0], color);
            }
        }
        for row in 0..rows {
            let a = first + row * 2;
            f.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    };
    strip(0.0, 0.5, 0.0, cloth);
    strip(0.5, 1.0, 0.0, cloth);
    for forward in [-0.015, 0.015] {
        strip(0.40, 0.60, forward, trim);
    }
}

#[cfg(test)]
mod tests {
    use cairnhold_sim::Cell;

    use super::*;
    use crate::terrain::point;

    #[test]
    fn camps_stand_on_open_ground_behind_each_army() {
        let sim = crate::first_match();
        assert_eq!(sim.havens().len(), 2);
        for haven in sim.havens() {
            let own = sim.battalions().iter().filter(|b| b.owner() == haven.owner);
            let nearest = own
                .map(|b| (b.position() - haven.position).length().to_f32())
                .fold(f32::MAX, f32::min);
            for out in shelters(back(sim.map(), haven)) {
                let x = haven.position.x.to_f32() + out.x * RADIUS;
                let y = haven.position.y.to_f32() - out.y * RADIUS;
                let open = sim.map().passable(Cell::containing(point(x, y)));
                assert!(open, "a shelter at {x}, {y} is blocked");
            }
            assert!((6.0..30.0).contains(&nearest), "{nearest} m away");
        }
    }
}
