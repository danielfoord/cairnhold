//! Draws rams and stone throwers. Their crews are drawn as soldiers.

use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy::prelude::*;
use cairnhold_sim::{Battalion, BattalionId, Cell, Visibility};

use crate::{
    Match,
    builder::Builder,
    buildings::Falling,
    loading::{MakeWorld, world_made},
    replay::{Follows, Redraw},
    step_match,
    terrain::point,
    walls::standing_height,
};

const WOOD: Vec3 = Vec3::new(0.210, 0.125, 0.060);
const DARK_WOOD: Vec3 = Vec3::new(0.110, 0.066, 0.034);
const IRON: Vec3 = Vec3::new(0.110, 0.115, 0.125);
const HIDE: Vec3 = Vec3::new(0.270, 0.190, 0.120);
const STONE: Vec3 = Vec3::new(0.300, 0.285, 0.250);

/// Metres from the ground to what a thrower's arm turns on.
const PIVOT: f32 = 4.4;
/// How far the arm leans back when it is ready, and forward after a shot. Radians
/// from upright.
const READY: f32 = 2.15;
const THROWN: f32 = -0.35;

pub struct EnginesPlugin;

impl Plugin for EnginesPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(MakeWorld, make_shapes)
            .add_systems(Redraw, follow_match)
            .add_systems(
                FixedUpdate,
                follow_match.after(step_match).run_if(world_made),
            )
            .add_systems(Update, animate.run_if(world_made));
    }
}

#[derive(Resource)]
struct Shapes {
    ram: [Handle<Mesh>; 2],
    thrower: [Handle<Mesh>; 2],
    material: Handle<StandardMaterial>,
}

/// A drawn engine. Positions are in metres east and north.
#[derive(Component)]
struct Engine {
    battalion: BattalionId,
    from: Vec2,
    to: Vec2,
    facing: Vec2,
    readiness: f32,
}

/// The part of an engine that moves when it strikes or shoots.
#[derive(Component, Clone, Copy, PartialEq)]
enum Part {
    /// The log of a ram.
    Log,
    /// The arm of a thrower.
    Arm,
}

fn wheels(f: &mut Builder, x: f32, along: f32, size: f32) {
    for (x, z) in [(-x, -along), (x, -along), (-x, along), (x, along)] {
        let at = Vec3::new(x, size, z);
        let half = Vec3::X * 0.09;
        f.limb(at - half, at + half, [size; 2], DARK_WOOD);
        f.limb(at - half * 1.4, at + half * 1.4, [size * 0.25; 2], IRON);
    }
}

fn beam(f: &mut Builder, from: Vec3, to: Vec3, size: f32) {
    f.limb(from, to, [size; 2], WOOD);
}

/// A roof on wheels, with room for the crew on both sides of the log.
fn ram() -> Mesh {
    let mut f = Builder::default();
    wheels(&mut f, 1.15, 1.9, 0.42);
    for x in [-1.05, 1.05] {
        beam(
            &mut f,
            Vec3::new(x, 0.55, -2.7),
            Vec3::new(x, 0.55, 2.7),
            0.10,
        );
        for z in [-2.4, 0.0, 2.4] {
            beam(&mut f, Vec3::new(x, 0.5, z), Vec3::new(x, 2.15, z), 0.08);
        }
    }
    // Hides over a ridge that runs from front to back.
    for side in [-1.0, 1.0] {
        let slope = |out: f32| {
            let (eave, top) = (Vec3::new(1.35 * side, 2.0, 0.0), Vec3::Y * 2.85);
            let corners = [eave, eave, top, top];
            let ends = [side, -side, -side, side];
            let mut i = 0;
            corners.map(|at| {
                i += 1;
                at + Vec3::Z * 2.9 * ends[i - 1] + Vec3::Y * out
            })
        };
        f.face(&slope(0.0), HIDE);
        let mut under = slope(-0.08);
        under.reverse();
        f.face(&under, HIDE * 0.5);
    }
    beam(
        &mut f,
        Vec3::new(0.0, 2.83, -2.95),
        Vec3::new(0.0, 2.83, 2.95),
        0.09,
    );
    f.build()
}

fn log() -> Mesh {
    let mut f = Builder::default();
    let at = |z: f32| Vec3::new(0.0, 1.15, z);
    f.limb(at(2.5), at(-2.9), [0.24, 0.28], WOOD * 0.8);
    f.limb(at(-2.8), at(-3.5), [0.34, 0.12], IRON);
    for z in [-1.8, 1.8] {
        f.limb(at(z), at(z) + Vec3::Y * 1.0, [0.03; 2], DARK_WOOD);
        f.limb(at(z - 0.1), at(z + 0.1), [0.30; 2], IRON);
    }
    f.build()
}

fn thrower() -> Mesh {
    let mut f = Builder::default();
    wheels(&mut f, 1.05, 1.6, 0.45);
    for x in [-0.85, 0.85] {
        beam(
            &mut f,
            Vec3::new(x, 0.6, -2.3),
            Vec3::new(x, 0.6, 2.3),
            0.13,
        );
        let top = Vec3::new(x, PIVOT, 0.0);
        for z in [-1.9, 1.9] {
            beam(&mut f, Vec3::new(x, 0.6, z), top, 0.11);
        }
        beam(&mut f, Vec3::new(x, 0.6, 0.0), top, 0.09);
        f.blob(top, Vec3::splat(0.2), Quat::IDENTITY, IRON);
    }
    for z in [-2.1, 0.0, 2.1] {
        beam(
            &mut f,
            Vec3::new(-0.95, 0.6, z),
            Vec3::new(0.95, 0.6, z),
            0.11,
        );
    }
    f.build()
}

/// Upright, with its axle at the middle.
fn arm() -> Mesh {
    let mut f = Builder::default();
    f.limb(Vec3::X * -0.85, Vec3::X * 0.85, [0.08; 2], IRON);
    f.limb(Vec3::Y * -1.5, Vec3::Y * 4.0, [0.17, 0.08], WOOD);
    // What pulls it round, and the cup for the rock.
    let half = Vec3::new(0.55, 0.5, 0.45);
    f.block(Vec3::Y * -1.7, half, Quat::IDENTITY, STONE * 0.7);
    f.blob(
        Vec3::Y * 4.0,
        Vec3::new(0.35, 0.16, 0.35),
        Quat::IDENTITY,
        DARK_WOOD,
    );
    f.build()
}

fn make_shapes(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(Shapes {
        ram: [meshes.add(ram()), meshes.add(log())],
        thrower: [meshes.add(thrower()), meshes.add(arm())],
        material: materials.add(StandardMaterial {
            perceptual_roughness: 0.85,
            reflectance: 0.25,
            ..default()
        }),
    });
}

/// Where the moving part is, from 0 right after a blow or shot to 1 when it is ready.
fn pose(part: Part, readiness: f32) -> Transform {
    // The swing itself takes this part of the time.
    const SWING: f32 = 0.05;
    let ease = |share: f32| {
        let share = share.clamp(0.0, 1.0);
        share * share * (3.0 - 2.0 * share)
    };
    match part {
        Part::Log => {
            let back = (readiness * TAU / 2.0).sin();
            let forward = (1.0 - readiness / SWING / 3.0).max(0.0);
            Transform::from_xyz(0.0, 0.0, 0.7 * back - 0.6 * forward)
        }
        Part::Arm => {
            let thrown = if readiness < SWING {
                ease(readiness / SWING)
            } else {
                1.0 - ease((readiness - SWING) / 0.85)
            };
            let lean = READY + (THROWN - READY) * thrown;
            Transform::from_xyz(0.0, PIVOT, 0.0).with_rotation(Quat::from_rotation_x(lean))
        }
    }
}

fn follow_match(
    mut commands: Commands,
    current: Res<Match>,
    shapes: Res<Shapes>,
    mut drawn: Query<(Entity, &mut Engine)>,
) {
    let view = current.view();
    let crewed = view.battalions().filter(|b| b.stats().crewed);
    let mut engines: HashMap<BattalionId, &Battalion> = crewed.map(|b| (b.id(), b)).collect();
    let place = |at: cairnhold_sim::Vec2| Vec2::new(at.x.to_f32(), at.y.to_f32());
    for (entity, mut engine) in &mut drawn {
        let Some(battalion) = engines.remove(&engine.battalion) else {
            let cell = Cell::containing(point(engine.to.x, engine.to.y));
            if view.visibility(cell) == Visibility::Visible {
                commands
                    .entity(entity)
                    .remove::<Engine>()
                    .insert(Falling(1.0));
            } else {
                commands.entity(entity).despawn();
            }
            continue;
        };
        engine.from = engine.to;
        engine.to = place(battalion.position());
        engine.facing = place(battalion.facing());
        engine.readiness = battalion.readiness().to_f32();
    }
    for (id, battalion) in engines {
        let (shape, part) = if battalion.stats().ranged.is_some() {
            (&shapes.thrower, Part::Arm)
        } else {
            (&shapes.ram, Part::Log)
        };
        let at = place(battalion.position());
        commands.spawn((
            Follows,
            Mesh3d(shape[0].clone()),
            MeshMaterial3d(shapes.material.clone()),
            Transform::from_xyz(at.x, 0.0, -at.y),
            Engine {
                battalion: id,
                from: at,
                to: at,
                facing: place(battalion.facing()),
                readiness: battalion.readiness().to_f32(),
            },
            children![(
                part,
                Mesh3d(shape[1].clone()),
                MeshMaterial3d(shapes.material.clone()),
                pose(part, 1.0),
            )],
        ));
    }
}

fn animate(
    current: Res<Match>,
    fixed: Res<Time<Fixed>>,
    mut engines: Query<(&Engine, &mut Transform)>,
    mut parts: Query<(&Part, &ChildOf, &mut Transform), Without<Engine>>,
) {
    let (map, share) = (current.0.map(), fixed.overstep_fraction());
    for (engine, mut transform) in &mut engines {
        let at = engine.from.lerp(engine.to, share);
        let ahead = engine.facing.normalize_or(Vec2::Y);
        let height = |at: Vec2| standing_height(map, at.x, at.y);
        // It leans with the ground under its front and back wheels.
        let (front, back) = (height(at + ahead * 1.8), height(at - ahead * 1.8));
        transform.translation = Vec3::new(at.x, (front + back) / 2.0, -at.y);
        let lean = ((front - back) / 3.6).atan();
        transform.rotation =
            Quat::from_rotation_y(-ahead.x.atan2(ahead.y)) * Quat::from_rotation_x(lean);
    }
    for (part, parent, mut transform) in &mut parts {
        if let Ok((engine, _)) = engines.get(parent.parent()) {
            *transform = pose(*part, engine.readiness);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_arm_swings_up_and_comes_back_down() {
        let tip = |readiness: f32| pose(Part::Arm, readiness) * (Vec3::Y * 4.0);
        // Ready: behind and near the ground. Thrown: high up, and ahead.
        for ready in [0.0, 1.0] {
            let at = tip(ready);
            assert!(at.z > 2.0 && (1.0..3.5).contains(&at.y), "{at}");
        }
        let thrown = tip(0.05);
        assert!(thrown.z < 0.0 && thrown.y > 7.5, "{thrown}");
    }

    #[test]
    fn a_log_reaches_farthest_as_it_strikes() {
        let ahead = |readiness: f32| -pose(Part::Log, readiness).translation.z;
        assert!(ahead(0.0) > 0.5);
        assert!(ahead(0.5) < -0.5);
        assert!(ahead(1.0).abs() < 0.01);
    }
}
