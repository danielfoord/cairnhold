//! Draws soldiers, and moves them smoothly between simulation ticks.

use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy::prelude::*;
use cairnhold_sim::{BattalionId, BattalionStats, Faction};

use crate::{
    Match,
    builder::Builder,
    loading::{MakeWorld, world_made},
    mounts::{self, fordlance, rootstag},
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
    reedguard: [Figure; 2],
    weirbow: [Figure; 2],
    mossbound: [Figure; 2],
    burrcaster: [Figure; 2],
    fordlance: [Figure; 2],
    rootstag: [Figure; 2],
    bridgeward: [Figure; 2],
    thornhedge: [Figure; 2],
    material: Handle<StandardMaterial>,
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Foot,
    Pike,
    Shooter,
    Rider,
}

/// Which figure someone is drawn as.
type Look = (Faction, Role);

fn look(stats: &BattalionStats) -> Look {
    let role = if stats.trample.is_some() {
        Role::Rider
    } else if stats.ranged.is_some() {
        Role::Shooter
    } else if stats.braces {
        Role::Pike
    } else {
        Role::Foot
    };
    (stats.faction, role)
}

impl Figures {
    fn of(&self, look: Look, far: bool) -> &Figure {
        let figures = match look {
            (Faction::Valemark, Role::Foot) => &self.bridgeward,
            (Faction::Valemark, Role::Pike) => &self.reedguard,
            (Faction::Valemark, Role::Rider) => &self.fordlance,
            (Faction::Valemark, Role::Shooter) => &self.weirbow,
            (Faction::HollowCourt, Role::Foot) => &self.mossbound,
            (Faction::HollowCourt, Role::Pike) => &self.thornhedge,
            (Faction::HollowCourt, Role::Shooter) => &self.burrcaster,
            (Faction::HollowCourt, Role::Rider) => &self.rootstag,
        };
        &figures[usize::from(far)]
    }
}

/// A drawn soldier. Positions are in metres east and north.
#[derive(Component)]
pub struct Drawn {
    id: u32,
    pub battalion: BattalionId,
    look: Look,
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
    let figure = |make: fn(Option<f32>, bool) -> Mesh| {
        [false, true].map(|far| Figure {
            standing: meshes.add(make(None, far)),
            walking: (0..FRAMES)
                .map(|frame| meshes.add(make(Some(frame as f32 / FRAMES as f32 * TAU), far)))
                .collect(),
        })
    };
    let [
        reedguard,
        weirbow,
        mossbound,
        burrcaster,
        fordlance,
        rootstag,
        bridgeward,
        thornhedge,
    ] = [
        reedguard, weirbow, mossbound, burrcaster, fordlance, rootstag, bridgeward, thornhedge,
    ]
    .map(figure);
    commands.insert_resource(Figures {
        reedguard,
        weirbow,
        mossbound,
        burrcaster,
        fordlance,
        rootstag,
        bridgeward,
        thornhedge,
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
                look(battalion.stats()),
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
    for (id, (at, rest, battalion, look, _)) in soldiers {
        // Different for each soldier, so they don't look stamped out.
        let vary = (id.wrapping_mul(2_654_435_769) >> 16) as f32 / 65_536.0;
        commands.spawn((
            Mesh3d(figures.of(look, true).standing.clone()),
            MeshMaterial3d(figures.material.clone()),
            Transform::from_xyz(at.x, 0.0, -at.y),
            Drawn {
                id,
                battalion,
                look,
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
        let figure = figures.of(drawn.look, far);
        let picture = if walking {
            let cycle = match drawn.look.1 {
                Role::Rider => mounts::STRIDE,
                _ => CYCLE,
            };
            &figure.walking[frame(drawn.walked, cycle)]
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

fn frame(walked: f32, cycle: f32) -> usize {
    ((walked / cycle).fract() * FRAMES as f32) as usize % FRAMES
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
    valemark(phase, coarse, Role::Pike)
}

/// A Valemark swordsman: ivory crest, plated shoulders and a great round shield.
fn bridgeward(phase: Option<f32>, coarse: bool) -> Mesh {
    valemark(phase, coarse, Role::Foot)
}

/// A Valemark archer: an ivory tabard, a teal hood and a bow as tall as they are.
fn weirbow(phase: Option<f32>, coarse: bool) -> Mesh {
    valemark(phase, coarse, Role::Shooter)
}

/// A Hollow Court footman: bone and root under moss, with antlers and a club.
fn mossbound(phase: Option<f32>, coarse: bool) -> Mesh {
    hollow_court(phase, coarse, Role::Foot)
}

/// A Hollow Court brute with a thorny back and a stake as long as a pike.
fn thornhedge(phase: Option<f32>, coarse: bool) -> Mesh {
    hollow_court(phase, coarse, Role::Pike)
}

/// A Hollow Court slinger, with a basket of burrs on their back.
fn burrcaster(phase: Option<f32>, coarse: bool) -> Mesh {
    hollow_court(phase, coarse, Role::Shooter)
}

fn valemark(phase: Option<f32>, coarse: bool, role: Role) -> Mesh {
    let archer = role == Role::Shooter;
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
    // Archers wear the same colours the other way round.
    let (cloth, trim) = if archer {
        (ivory * 0.8, teal)
    } else {
        (teal, ivory)
    };
    // Tabard: chest, and a skirt that flares over the legs.
    f.limb(
        at(0.0, 1.06, 0.0),
        at(0.0, 0.62, 0.0),
        [0.165, 0.250],
        cloth,
    );
    f.blob(
        at(0.0, 1.22, 0.0),
        Vec3::new(0.215, 0.270, 0.150),
        none,
        cloth,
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
        trim,
    );
    // Padded shoulders and a mail collar.
    for side in [-1.0, 1.0] {
        f.blob(
            at(0.205 * side, 1.40, 0.0),
            Vec3::new(0.095, 0.080, 0.100),
            none,
            trim,
        );
    }
    f.limb(
        at(0.0, 1.40, 0.0),
        at(0.0, 1.60, 0.0),
        [0.150, 0.095],
        steel * 0.7,
    );
    if archer {
        // A hood that falls onto the shoulders.
        f.blob(
            at(0.0, 1.62, -0.035),
            Vec3::new(0.085, 0.110, 0.095),
            none,
            skin,
        );
        f.blob(
            at(0.0, 1.68, 0.025),
            Vec3::new(0.128, 0.140, 0.130),
            none,
            teal,
        );
        f.limb(
            at(0.0, 1.66, 0.05),
            at(0.0, 1.38, 0.05),
            [0.120, 0.215],
            teal,
        );
        f.limb(
            at(0.0, 1.74, 0.10),
            at(0.0, 1.60, 0.26),
            [0.075, 0.010],
            teal,
        );
        // A quiver across the back.
        let (low, high) = (at(0.12, 1.02, 0.17), at(-0.13, 1.50, 0.20));
        f.limb(low, high, [0.060, 0.075], leather);
        for (x, z) in [(-0.03, 0.0), (0.03, 0.02), (0.0, -0.03)] {
            let nock = high + Vec3::new(x - 0.06, 0.15, z);
            f.limb(high + Vec3::new(x, 0.0, z), nock, [0.012, 0.012], wood);
            f.blob(nock, Vec3::new(0.022, 0.050, 0.022), none, trim * 1.4);
        }
        // The bow, held out in the left hand.
        let grip = at(-0.270, 1.22, -0.400);
        f.limb(at(-0.215, 1.40, 0.0), grip, [0.070, 0.045], ivory * 0.85);
        f.blob(grip, Vec3::splat(0.052), none, leather);
        let tips = [-1.0, 1.0].map(|end: f32| {
            let middle = grip + Vec3::new(0.0, 0.48 * end, 0.04);
            let tip = grip + Vec3::new(0.0, 0.88 * end, 0.22);
            f.limb(grip, middle, [0.030, 0.026], wood * 1.3);
            f.limb(middle, tip, [0.026, 0.010], wood * 1.3);
            tip
        });
        let string = at(0.02, 1.27, -0.120);
        for tip in tips {
            f.limb(tip, string, [0.006, 0.006], ivory);
        }
        // The right hand on the string.
        let elbow = at(0.330, 1.33, 0.080);
        f.limb(at(0.215, 1.40, 0.0), elbow, [0.070, 0.055], ivory * 0.85);
        f.limb(elbow, string, [0.055, 0.042], ivory * 0.85);
        f.blob(string, Vec3::splat(0.048), none, leather);
        return f.build();
    }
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
    if role == Role::Foot {
        // Plates on the shoulders and a crest along the helmet.
        for side in [-1.0, 1.0] {
            let plate = Vec3::new(0.125, 0.085, 0.130);
            f.blob(at(0.225 * side, 1.43, 0.0), plate, none, steel);
        }
        for i in 0..5 {
            let back = i as f32 * 0.055 - 0.10;
            let tall = 0.115 - (back * 2.2).powi(2);
            let size = Vec3::new(0.026, tall, 0.045);
            f.blob(at(0.0, 1.86, back), size, none, ivory * 1.2);
        }
        // The sword, held low and forward.
        let swing = phase.map_or(0.0, |phase| phase.sin() * 0.08);
        let hand = at(0.330, 1.04, -0.260 + swing);
        let elbow = at(0.330, 1.12, 0.050);
        f.limb(at(0.215, 1.40, 0.0), elbow, [0.075, 0.058], ivory * 0.85);
        f.limb(elbow, hand, [0.058, 0.046], steel * 0.8);
        f.blob(hand, Vec3::splat(0.055), none, leather);
        let along = Vec3::new(-0.10, 0.72, -0.69).normalize();
        f.limb(
            hand - along * 0.16,
            hand + along * 0.08,
            [0.024, 0.024],
            leather,
        );
        f.blob(hand - along * 0.18, Vec3::splat(0.036), none, brass);
        let guard = hand + along * 0.09;
        f.limb(
            guard - Vec3::X * 0.13,
            guard + Vec3::X * 0.13,
            [0.022, 0.022],
            brass,
        );
        f.limb(guard, guard + along * 0.72, [0.040, 0.028], steel * 1.4);
        f.limb(
            guard + along * 0.72,
            guard + along * 0.88,
            [0.028, 0.002],
            steel * 1.4,
        );
        // The shield covers them from chin to knee.
        let grip = at(-0.290, 1.10, -0.200);
        f.limb(at(-0.215, 1.40, 0.0), grip, [0.075, 0.050], ivory * 0.85);
        let turn = Quat::from_rotation_y(0.30);
        let shield = grip + Vec3::new(-0.02, 0.0, -0.05);
        let front = |out: f32| shield + turn * Vec3::new(0.0, 0.0, -out);
        f.blob(shield, Vec3::new(0.385, 0.385, 0.045), turn, brass);
        f.blob(
            front(0.012),
            Vec3::new(0.350, 0.350, 0.046),
            turn,
            teal * 1.3,
        );
        f.blob(front(0.026), Vec3::new(0.195, 0.195, 0.044), turn, ivory);
        f.blob(front(0.050), Vec3::new(0.085, 0.085, 0.050), turn, brass);
        return f.build();
    }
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

fn hollow_court(phase: Option<f32>, coarse: bool, role: Role) -> Mesh {
    let slinger = role == Role::Shooter;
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
    if slinger {
        // A woven basket of burrs, high on the back.
        let basket = at(0.0, 1.30, 0.30);
        f.limb(basket, basket + Vec3::Y * 0.36, [0.150, 0.215], root * 1.9);
        for (x, z) in [(-0.10, 0.0), (0.09, 0.05), (0.0, -0.09), (0.02, 0.12)] {
            burr(&mut f, basket + Vec3::new(x, 0.40, z), 0.075);
        }
        // One arm back with the sling, the other out for balance.
        let hands = [
            (-1.0, at(-0.46, 1.18, -0.16), at(-0.50, 1.10, -0.50)),
            (1.0, at(0.50, 1.32, 0.10), at(0.52, 1.66, 0.22)),
        ];
        for (side, elbow, hand) in hands {
            f.limb(at(0.25 * side, 1.30, -0.02), elbow, [0.075, 0.050], root);
            f.limb(elbow, hand, [0.050, 0.036], bone);
            f.blob(hand, Vec3::splat(0.052), none, root);
        }
        let hand = hands[1].2;
        let pouch = hand + Vec3::new(0.08, 0.10, 0.48);
        f.limb(hand, pouch, [0.014, 0.014], bright_moss);
        burr(&mut f, pouch, 0.095);
        return f.build();
    }
    if role == Role::Pike {
        // Thorns stand out of the moss, all along the back.
        for i in 0..11 {
            let (across, down) = ((i * 4 % 11) as f32 / 10.0 - 0.5, (i % 4) as f32 / 3.0);
            let from = at(across * 0.50, 1.46 - down * 0.32, 0.10 + down * 0.10);
            let out = Vec3::new(across * 0.55, 0.42 - down * 0.30, 0.34 + down * 0.10);
            f.limb(from, from + out, [0.042, 0.003], root * 2.0);
        }
        // Both hands on a stake of twisted briar, point up and forward.
        let sway = phase.map_or(0.0, |phase| phase.sin() * 0.04);
        let along = Vec3::new(-0.04, 0.80, -0.60).normalize();
        let low = at(0.26, 0.86, -0.14 + sway);
        let hands = [(1.0, low), (-1.0, low + along * 0.52)];
        for (side, hand) in hands {
            let elbow = at(0.40 * side, 1.02, -0.02);
            f.limb(at(0.25 * side, 1.30, -0.02), elbow, [0.085, 0.060], root);
            f.limb(elbow, hand, [0.060, 0.044], bone);
            f.blob(hand, Vec3::splat(0.060), none, root);
        }
        let (end, tip) = (low - along * 0.70, low + along * 2.35);
        f.limb(end, tip, [0.040, 0.034], root * 1.7);
        f.limb(tip, tip + along * 0.42, [0.052, 0.002], bone * 1.1);
        for i in 0..9 {
            let from = low + along * (0.80 + i as f32 * 0.17);
            let angle = i as f32 * 2.4;
            let out = Vec3::new(angle.cos(), 0.35, angle.sin()) * 0.15;
            f.limb(from, from + out, [0.024, 0.002], root * 2.2);
        }
        return f.build();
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

/// A ball of thorns.
pub fn burr(figure: &mut Builder, center: Vec3, size: f32) {
    let shell = Vec3::new(0.230, 0.120, 0.030);
    figure.blob(center, Vec3::splat(size), Quat::IDENTITY, shell);
    for i in 0..9 {
        let up = 1.0 - (i as f32 + 0.5) / 4.5;
        let (angle, flat) = (i as f32 * 2.4, (1.0 - up * up).sqrt());
        let out = Vec3::new(angle.cos() * flat, up, angle.sin() * flat);
        let (from, to) = (center + out * size * 0.7, center + out * size * 1.9);
        figure.limb(from, to, [size * 0.24, size * 0.02], shell * 1.6);
    }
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
            .map(|i| frame((i as f32 + 0.5) * CYCLE / FRAMES as f32, CYCLE))
            .collect();
        let expected: Vec<usize> = (0..FRAMES).chain(0..FRAMES).collect();
        assert_eq!(shown, expected);
    }

    #[test]
    fn figures_stand_on_the_ground() {
        let on_foot = [
            reedguard, weirbow, mossbound, burrcaster, bridgeward, thornhedge,
        ]
        .map(|make| (make, false));
        let mounted = [fordlance, rootstag].map(|make| (make, true));
        for (make, rides) in on_foot.into_iter().chain(mounted) {
            for phase in [None, Some(0.0), Some(1.0), Some(2.5), Some(4.0)] {
                for coarse in [false, true] {
                    let mesh = make(phase, coarse);
                    let positions = mesh
                        .attribute(Mesh::ATTRIBUTE_POSITION)
                        .and_then(|positions| positions.as_float3())
                        .unwrap();
                    let lowest = positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
                    // All four hooves leave the ground for a moment in a gallop.
                    let highest = if rides && phase.is_some() { 0.25 } else { 0.08 };
                    assert!(
                        (-0.05..highest).contains(&lowest),
                        "lowest point at {lowest}"
                    );
                }
            }
        }
    }

    #[test]
    fn far_figures_have_under_half_the_triangles() {
        for make in [
            reedguard, weirbow, mossbound, burrcaster, fordlance, rootstag, bridgeward, thornhedge,
        ] {
            let [near, far] = [false, true].map(|far| {
                let mesh = make(None, far);
                mesh.indices().unwrap().len() / 3
            });
            assert!(far * 2 < near, "{far} of {near}");
        }
    }
}
