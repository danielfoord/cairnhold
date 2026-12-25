//! Draws soldiers, and moves them smoothly between simulation ticks.

use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy::prelude::*;
use cairnhold_sim::{BattalionId, Faction};

use crate::{
    Match,
    builder::Builder,
    loading::{MakeWorld, world_made},
    settings::Settings,
    step_match,
    terrain::drawn_height,
};

/// Pictures in one walking cycle of two steps.
const FRAMES: usize = 10;
/// Seconds that a blow takes to show.
const LUNGE: f32 = 0.45;
/// Seconds that the fallen take to fall, and then to go.
const FALL: f32 = 0.5;
const GONE: f32 = 12.0;

/// Metres walked in one cycle.
const CYCLE: f32 = 2.3;

pub struct SoldiersPlugin;

impl Plugin for SoldiersPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(MakeWorld, make_figures)
            .add_systems(
                FixedUpdate,
                // While shaders load too, as soldiers need theirs.
                follow_match.after(step_match).run_if(world_made),
            )
            .add_systems(Update, (animate, fall).run_if(world_made));
    }
}

/// The meshes for one kind of soldier.
struct Figure {
    standing: Handle<Mesh>,
    walking: Vec<Handle<Mesh>>,
}

#[derive(Resource)]
struct Figures {
    /// Close by, then far away.
    valemark: [Figure; 2],
    hollow_court: [Figure; 2],
    material: Handle<StandardMaterial>,
}

impl Figures {
    fn of(&self, faction: Faction, far: bool) -> &Figure {
        let figures = match faction {
            Faction::Valemark => &self.valemark,
            Faction::HollowCourt => &self.hollow_court,
        };
        &figures[usize::from(far)]
    }
}

/// A drawn soldier. Positions are in metres east and north.
#[derive(Component)]
pub struct Drawn {
    id: u32,
    pub battalion: BattalionId,
    faction: Faction,
    /// At the last tick but one, and at the last tick.
    from: Vec2,
    to: Vec2,
    /// Which way they should face when standing. Radians clockwise from north.
    rest: f32,
    /// Which way they are drawn facing.
    turn: f32,
    /// Metres walked, to choose the picture.
    walked: f32,
    /// Seconds since their last blow.
    struck: f32,
    size: f32,
}

fn make_figures(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut figure = |make: fn(Option<f32>, bool) -> Mesh| {
        [false, true].map(|far| Figure {
            standing: meshes.add(make(None, far)),
            walking: (0..FRAMES)
                .map(|frame| meshes.add(make(Some(frame as f32 / FRAMES as f32 * TAU), far)))
                .collect(),
        })
    };
    let (valemark, hollow_court) = (figure(reedguard), figure(mossbound));
    commands.insert_resource(Figures {
        valemark,
        hollow_court,
        material: materials.add(StandardMaterial {
            perceptual_roughness: 0.75,
            reflectance: 0.3,
            ..default()
        }),
    });
}

/// Takes over the positions after each tick. Adds new soldiers and removes lost ones.
fn follow_match(
    mut commands: Commands,
    current: Res<Match>,
    figures: Res<Figures>,
    mut drawn: Query<(Entity, &mut Drawn, &Transform)>,
) {
    let mut soldiers = HashMap::new();
    for battalion in current.0.battalions() {
        let facing = battalion.facing();
        for soldier in battalion.soldiers() {
            // Someone who is fighting faces their enemy.
            let facing = soldier.foe.unwrap_or(facing);
            let rest = facing.x.to_f32().atan2(facing.y.to_f32());
            let at = Vec2::new(soldier.position.x.to_f32(), soldier.position.y.to_f32());
            let about = (
                at,
                rest,
                battalion.id(),
                battalion.stats().faction,
                soldier.just_struck(),
            );
            soldiers.insert(soldier.id, about);
        }
    }
    for (entity, mut drawn, transform) in &mut drawn {
        match soldiers.remove(&drawn.id) {
            Some((at, rest, _, _, struck)) => {
                if struck {
                    drawn.struck = 0.0;
                }
                drawn.from = drawn.to;
                drawn.to = at;
                drawn.rest = rest;
            }
            None => {
                commands.entity(entity).remove::<Drawn>().insert(Fallen {
                    seconds: 0.0,
                    upright: *transform,
                });
            }
        }
    }
    for (id, (at, rest, battalion, faction, _)) in soldiers {
        // Different for each soldier, so they don't look stamped out.
        let vary = (id.wrapping_mul(2_654_435_769) >> 16) as f32 / 65_536.0;
        commands.spawn((
            Mesh3d(figures.of(faction, true).standing.clone()),
            MeshMaterial3d(figures.material.clone()),
            Transform::from_xyz(at.x, 0.0, -at.y),
            Drawn {
                id,
                battalion,
                faction,
                from: at,
                to: at,
                rest,
                turn: rest,
                walked: vary * CYCLE,
                struck: LUNGE,
                size: 0.95 + 0.1 * vary,
            },
        ));
    }
}

fn animate(
    current: Res<Match>,
    figures: Res<Figures>,
    fixed: Res<Time<Fixed>>,
    time: Res<Time>,
    settings: Res<Settings>,
    camera: Single<&Transform, (With<Camera3d>, Without<Drawn>)>,
    mut drawn: Query<(&mut Drawn, &mut Transform, &mut Mesh3d)>,
) {
    let (map, share) = (current.0.map(), fixed.overstep_fraction());
    let detailed = settings.quality.soldier_detail as f32;
    let seconds = time.delta_secs();
    let ticks = seconds / fixed.timestep().as_secs_f32();
    for (mut drawn, mut transform, mut mesh) in &mut drawn {
        let at = drawn.from.lerp(drawn.to, share);
        let step = drawn.to - drawn.from;
        // Under a third of a metre per second is shuffling, not walking.
        let walking = step.length() > 0.3 * fixed.timestep().as_secs_f32();
        let wanted = if walking {
            step.x.atan2(step.y)
        } else {
            drawn.rest
        };
        drawn.turn = turn_towards(drawn.turn, wanted, 1.0 - (-10.0 * seconds).exp());
        drawn.walked += step.length() * ticks;

        transform.translation = Vec3::new(at.x, drawn_height(map, at.x, at.y), -at.y);
        drawn.struck += seconds;
        // Lean into a blow and back.
        let lunge = ((drawn.struck / LUNGE).min(1.0) * TAU / 2.0).sin();
        transform.rotation =
            Quat::from_rotation_y(-drawn.turn) * Quat::from_rotation_x(-0.42 * lunge);
        transform.scale = Vec3::splat(drawn.size);

        let far = camera.translation.distance(transform.translation) > detailed;
        let figure = figures.of(drawn.faction, far);
        let picture = if walking {
            &figure.walking[frame(drawn.walked)]
        } else {
            &figure.standing
        };
        if mesh.0 != *picture {
            mesh.0 = picture.clone();
        }
    }
}

/// Someone who has died. They fall, lie there, and sink into the ground.
#[derive(Component)]
struct Fallen {
    seconds: f32,
    upright: Transform,
}

fn fall(
    mut commands: Commands,
    time: Res<Time>,
    mut fallen: Query<(Entity, &mut Fallen, &mut Transform)>,
) {
    for (entity, mut fallen, mut transform) in &mut fallen {
        fallen.seconds += time.delta_secs();
        if fallen.seconds > GONE {
            commands.entity(entity).despawn();
            continue;
        }
        let down = (fallen.seconds / FALL).min(1.0).powi(2);
        let sunk = (fallen.seconds - GONE + 2.0).max(0.0) * 0.25;
        *transform = fallen.upright;
        transform.rotate_local_x(down * TAU * 0.24);
        transform.translation.y += 0.12 * down - sunk;
    }
}

fn frame(walked: f32) -> usize {
    ((walked / CYCLE).fract() * FRAMES as f32) as usize % FRAMES
}

/// Part of the way from one direction to another, the short way round.
fn turn_towards(from: f32, to: f32, share: f32) -> f32 {
    let half = TAU / 2.0;
    from + ((to - from + half).rem_euclid(TAU) - half) * share
}

/// Legs with bent knees. Returns how far the body rises.
fn legs(
    figure: &mut Builder,
    phase: Option<f32>,
    hip: Vec3,
    thickness: [f32; 3],
    colors: [Vec3; 2],
) {
    for (side, offset) in [(-1.0, 0.0), (1.0, TAU / 2.0)] {
        let (swing, lift) = match phase {
            Some(phase) => {
                let angle = phase + offset;
                (angle.sin() * 0.62, angle.cos().max(0.0) * 0.75)
            }
            None => (side * 0.10, 0.0),
        };
        let hip = Vec3::new(hip.x * side, hip.y, hip.z);
        let length = hip.y / 2.0;
        // Forward is -z.
        let down = |angle: f32| Vec3::new(0.0, -angle.cos(), -angle.sin()) * length;
        let knee = hip + down(swing + lift * 0.4);
        let mut ankle = knee + down(swing - lift);
        ankle.y = ankle.y.max(0.07);
        figure.limb(hip, knee, [thickness[0], thickness[1]], colors[0]);
        figure.limb(knee, ankle, [thickness[1], thickness[2]], colors[1]);
        figure.blob(
            ankle + Vec3::new(0.0, -0.01, -0.06),
            Vec3::new(thickness[2] * 1.15, 0.06, 0.14),
            Quat::IDENTITY,
            colors[1] * 0.8,
        );
    }
}

/// How much the body rises and falls while walking.
fn bob(phase: Option<f32>) -> Vec3 {
    Vec3::Y * phase.map_or(0.0, |phase| (phase * 2.0).cos() * 0.035)
}

/// A Valemark pikeman: teal tabard, wide-brimmed helmet, reed-leaf shield.
fn reedguard(phase: Option<f32>, coarse: bool) -> Mesh {
    let teal = Vec3::new(0.012, 0.130, 0.140);
    let ivory = Vec3::new(0.620, 0.560, 0.430);
    let steel = Vec3::new(0.330, 0.350, 0.370);
    let leather = Vec3::new(0.095, 0.052, 0.028);
    let skin = Vec3::new(0.440, 0.250, 0.170);
    let brass = Vec3::new(0.480, 0.290, 0.070);
    let wood = Vec3::new(0.210, 0.125, 0.060);

    let mut f = Builder {
        coarse,
        ..default()
    };
    let up = bob(phase);
    let at = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) + up;
    let none = Quat::IDENTITY;
    legs(
        &mut f,
        phase,
        Vec3::new(0.10, 0.90, 0.0),
        [0.095, 0.075, 0.060],
        [Vec3::new(0.110, 0.095, 0.075), leather],
    );
    // Tabard: chest, and a skirt that flares over the legs.
    f.limb(at(0.0, 1.06, 0.0), at(0.0, 0.62, 0.0), [0.165, 0.250], teal);
    f.blob(
        at(0.0, 1.22, 0.0),
        Vec3::new(0.215, 0.270, 0.150),
        none,
        teal,
    );
    f.blob(
        at(0.0, 1.03, 0.0),
        Vec3::new(0.190, 0.040, 0.165),
        none,
        leather,
    );
    f.blob(
        at(0.0, 1.27, -0.125),
        Vec3::new(0.060, 0.120, 0.040),
        none,
        ivory,
    );
    // Padded shoulders and a mail collar.
    for side in [-1.0, 1.0] {
        f.blob(
            at(0.205 * side, 1.40, 0.0),
            Vec3::new(0.095, 0.080, 0.100),
            none,
            ivory,
        );
    }
    f.limb(
        at(0.0, 1.40, 0.0),
        at(0.0, 1.60, 0.0),
        [0.150, 0.095],
        steel * 0.7,
    );
    // Head and helmet.
    f.blob(
        at(0.0, 1.64, -0.015),
        Vec3::new(0.090, 0.115, 0.100),
        none,
        skin,
    );
    f.blob(
        at(0.0, 1.705, 0.0),
        Vec3::new(0.205, 0.022, 0.215),
        none,
        steel,
    );
    f.blob(
        at(0.0, 1.735, 0.0),
        Vec3::new(0.122, 0.115, 0.128),
        none,
        steel,
    );
    f.blob(
        at(0.0, 1.85, 0.0),
        Vec3::new(0.022, 0.035, 0.022),
        none,
        brass,
    );
    // Right arm, holding the pike upright.
    let sway = phase.map_or(0.0, |phase| phase.sin() * 0.03);
    let hand = at(0.300, 1.13, -0.200 + sway);
    let elbow = at(0.315, 1.13, 0.040);
    f.limb(at(0.215, 1.40, 0.0), elbow, [0.070, 0.055], ivory * 0.85);
    f.limb(elbow, hand, [0.055, 0.045], ivory * 0.85);
    f.blob(hand, Vec3::splat(0.055), none, leather);
    let lean = Vec3::new(0.0, 1.0, -0.05).normalize();
    let tip = hand + lean * 2.55;
    f.limb(hand - lean * 1.0, tip, [0.024, 0.018], wood);
    f.limb(tip - lean * 0.05, tip + lean * 0.05, [0.034, 0.045], brass);
    f.limb(
        tip + lean * 0.05,
        tip + lean * 0.42,
        [0.045, 0.002],
        steel * 1.4,
    );
    // Left arm behind a tall, narrow shield.
    let grip = at(-0.300, 1.10, -0.170);
    f.limb(at(-0.215, 1.40, 0.0), grip, [0.070, 0.050], ivory * 0.85);
    let turn = Quat::from_rotation_y(0.35);
    let shield = grip + Vec3::new(-0.02, 0.0, -0.05);
    f.blob(shield, Vec3::new(0.225, 0.470, 0.035), turn, ivory);
    f.blob(
        shield + turn * Vec3::new(0.0, 0.0, -0.012),
        Vec3::new(0.150, 0.360, 0.036),
        turn,
        teal * 1.3,
    );
    f.blob(
        shield + turn * Vec3::new(0.0, 0.0, -0.030),
        Vec3::new(0.030, 0.430, 0.030),
        turn,
        brass,
    );
    f.build()
}

/// A Hollow Court footman: bone and root under moss, with antlers and a club.
fn mossbound(phase: Option<f32>, coarse: bool) -> Mesh {
    let bone = Vec3::new(0.520, 0.460, 0.330);
    let root = Vec3::new(0.105, 0.066, 0.040);
    let moss = Vec3::new(0.075, 0.115, 0.022);
    let bright_moss = Vec3::new(0.150, 0.190, 0.035);
    let amber = Vec3::new(1.000, 0.420, 0.040);

    let mut f = Builder {
        coarse,
        ..default()
    };
    let up = bob(phase);
    let at = |x: f32, y: f32, z: f32| Vec3::new(x, y, z) + up;
    let none = Quat::IDENTITY;
    legs(
        &mut f,
        phase,
        Vec3::new(0.15, 0.80, 0.05),
        [0.085, 0.055, 0.045],
        [root, bone],
    );
    // A hunched back under a heap of moss.
    let hunch = Quat::from_rotation_x(-0.55);
    f.blob(
        at(0.0, 0.92, 0.04),
        Vec3::new(0.200, 0.200, 0.170),
        none,
        root,
    );
    f.blob(
        at(0.0, 1.17, -0.02),
        Vec3::new(0.270, 0.310, 0.210),
        hunch,
        root * 1.2,
    );
    for (x, y, z, size, color) in [
        (0.00, 1.38, 0.08, 0.230, moss),
        (-0.22, 1.36, -0.02, 0.165, bright_moss),
        (0.23, 1.33, 0.00, 0.175, moss * 0.8),
        (0.06, 1.20, 0.18, 0.200, moss * 0.7),
        (-0.12, 1.08, 0.17, 0.160, bright_moss * 0.8),
    ] {
        f.blob(at(x, y, z), Vec3::new(size, size * 0.72, size), none, color);
    }
    // Strands hanging from it.
    for i in 0..9 {
        let angle = 0.35 + i as f32 / 8.0 * (TAU / 2.0 - 0.7);
        let (x, z) = (angle.cos() * 0.27, angle.sin() * 0.22);
        let length = 0.34 + 0.13 * (i * 5 % 4) as f32 / 3.0;
        f.limb(
            at(x, 1.20, z),
            at(x * 1.12, 1.20 - length, z * 1.25),
            [0.055, 0.008],
            if i % 2 == 0 { moss } else { bright_moss * 0.75 },
        );
    }
    // A long skull, carried low and forward.
    let face = Quat::from_rotation_x(-0.45);
    let head = at(0.0, 1.43, -0.27);
    f.limb(at(0.0, 1.32, -0.08), head, [0.090, 0.065], root);
    f.blob(head, Vec3::new(0.095, 0.100, 0.125), face, bone);
    f.blob(
        head + Vec3::new(0.0, -0.075, -0.115),
        Vec3::new(0.052, 0.050, 0.120),
        face,
        bone * 0.9,
    );
    for side in [-1.0, 1.0] {
        f.blob(
            head + Vec3::new(0.062 * side, 0.005, -0.085),
            Vec3::splat(0.022),
            none,
            amber,
        );
        // Antlers: a curved beam with three tines.
        let points = [
            (0.05, 0.07, 0.02),
            (0.20, 0.20, 0.08),
            (0.31, 0.38, 0.06),
            (0.30, 0.58, -0.04),
        ]
        .map(|(x, y, z)| head + Vec3::new(x * side, y, z));
        for (i, pair) in points.windows(2).enumerate() {
            let thick = 0.030 - 0.008 * i as f32;
            f.limb(pair[0], pair[1], [thick, thick - 0.008], bone);
        }
        for (i, (x, y, z)) in [
            (0.10, 0.17, -0.13),
            (0.12, 0.13, 0.05),
            (-0.09, 0.15, -0.06),
        ]
        .into_iter()
        .enumerate()
        {
            let tine = points[i + 1] + Vec3::new(x * side, y, z);
            f.limb(points[i + 1], tine, [0.020, 0.004], bone * 1.1);
        }
    }
    // Long arms. The right one drags a knotted club.
    let swing = phase.map_or(0.0, |phase| phase.sin() * 0.22);
    for side in [-1.0, 1.0] {
        let elbow = at(0.37 * side, 1.02, -0.02 + swing * side * 0.5);
        let hand = at(0.36 * side, 0.70, -0.20 + swing * side);
        f.limb(at(0.25 * side, 1.30, -0.02), elbow, [0.075, 0.050], root);
        f.limb(elbow, hand, [0.050, 0.036], bone);
        f.blob(hand, Vec3::splat(0.052), none, root);
        if side > 0.0 {
            let end = hand + Vec3::new(0.05, 0.42, -0.46);
            f.limb(
                hand - Vec3::new(0.02, 0.14, -0.15),
                end,
                [0.030, 0.075],
                root * 1.5,
            );
            f.blob(end, Vec3::new(0.125, 0.135, 0.125), none, root * 1.3);
            for (x, y, z) in [
                (0.13, 0.07, -0.04),
                (-0.12, 0.09, -0.06),
                (0.02, 0.07, -0.16),
            ] {
                f.limb(end, end + Vec3::new(x, y, z), [0.040, 0.004], bone);
            }
        }
    }
    f.build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_the_short_way_round() {
        let turned = turn_towards(TAU - 0.1, 0.1, 0.5);
        assert!((turned - TAU).abs() < 1e-4, "{turned}");
        let turned = turn_towards(0.1, TAU - 0.1, 0.5);
        assert!(turned.abs() < 1e-4, "{turned}");
    }

    #[test]
    fn walking_shows_every_picture_in_order() {
        let shown: Vec<usize> = (0..FRAMES * 2)
            .map(|i| frame((i as f32 + 0.5) * CYCLE / FRAMES as f32))
            .collect();
        let expected: Vec<usize> = (0..FRAMES).chain(0..FRAMES).collect();
        assert_eq!(shown, expected);
    }

    #[test]
    fn figures_stand_on_the_ground() {
        for make in [reedguard, mossbound] {
            for phase in [None, Some(0.0), Some(1.0), Some(2.5), Some(4.0)] {
                for coarse in [false, true] {
                    let mesh = make(phase, coarse);
                    let positions = mesh
                        .attribute(Mesh::ATTRIBUTE_POSITION)
                        .and_then(|positions| positions.as_float3())
                        .unwrap();
                    let lowest = positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
                    assert!((-0.05..0.08).contains(&lowest), "lowest point at {lowest}");
                }
            }
        }
    }

    #[test]
    fn far_figures_have_under_half_the_triangles() {
        for make in [reedguard, mossbound] {
            let [near, far] = [false, true].map(|far| {
                let mesh = make(None, far);
                mesh.indices().unwrap().len() / 3
            });
            assert!(far * 2 < near, "{far} of {near}");
        }
    }
}
