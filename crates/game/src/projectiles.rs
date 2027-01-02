//! Draws arrows and burrs in the air.

use std::collections::HashMap;

use bevy::{light::NotShadowCaster, prelude::*};
use cairnhold_sim::{Faction, Projectile};

use crate::{
    Match,
    builder::Builder,
    loading::{MakeWorld, world_made},
    replay::{Follows, Redraw},
    soldiers::{burr, flame},
    step_match,
    walls::standing_height,
};

/// Metres above the ground at which shots start and end.
const HANDS: f32 = 1.4;
const CHEST: f32 = 0.9;
/// Where an arrow is as it leaves the bow of the Weirbow's model: how far ahead of the archer,
/// how far to their right, and how high.
const BOW: [f32; 3] = [0.6, 0.0, 1.85];
/// The same for a burr and the sling of the Burrcaster's model.
const SLING: [f32; 3] = [0.25, 0.8, 1.65];

pub struct ProjectilesPlugin;

impl Plugin for ProjectilesPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(MakeWorld, make_shapes)
            .add_systems(Redraw, follow_match)
            .add_systems(
                FixedUpdate,
                follow_match.after(step_match).run_if(world_made),
            )
            .add_systems(Update, fly.run_if(world_made));
    }
}

#[derive(Resource)]
struct Shapes {
    arrow: Handle<Mesh>,
    burr: Handle<Mesh>,
    rock: Handle<Mesh>,
    fire: Handle<Mesh>,
    drops: Handle<Mesh>,
    material: Handle<StandardMaterial>,
    burning: Handle<StandardMaterial>,
    venom: Handle<StandardMaterial>,
}

/// A drawn projectile, in metres east, up and south.
#[derive(Component)]
struct Flying {
    id: u32,
    from: Vec3,
    to: Vec3,
    shot: f32,
    lands: f32,
    /// The height of its arc, for each metre it flies.
    arc: f32,
}

impl Flying {
    /// Where it is, after this many ticks of the match.
    fn at(&self, ticks: f32) -> Vec3 {
        let share = ((ticks - self.shot) / (self.lands - self.shot)).clamp(0.0, 1.0);
        let arc = self.from.distance(self.to) * self.arc * 4.0 * share * (1.0 - share);
        self.from.lerp(self.to, share) + Vec3::Y * arc
    }
}

/// An arrow that points north. Larger than life, to be seen from above.
fn arrow() -> Mesh {
    let mut arrow = Builder::default();
    let (wood, steel) = (Vec3::new(0.30, 0.19, 0.10), Vec3::splat(0.55));
    let tip = Vec3::NEG_Z * 0.60;
    arrow.limb(Vec3::Z * 0.60, tip, [0.020, 0.020], wood);
    arrow.limb(tip, tip + Vec3::NEG_Z * 0.17, [0.045, 0.002], steel);
    let feathers = [Vec3::Z * 0.60, Vec3::Z * 0.38];
    arrow.limb(
        feathers[0],
        feathers[1],
        [0.060, 0.022],
        Vec3::new(0.75, 0.70, 0.58),
    );
    arrow.build()
}

fn rock() -> Mesh {
    let mut rock = Builder::default();
    let stone = Vec3::new(0.30, 0.285, 0.25);
    rock.blob(
        Vec3::ZERO,
        Vec3::new(0.50, 0.42, 0.46),
        Quat::IDENTITY,
        stone,
    );
    let turn = Quat::from_rotation_y(0.8);
    rock.blob(
        Vec3::new(0.12, 0.10, 0.08),
        Vec3::splat(0.38),
        turn,
        stone * 0.8,
    );
    rock.build()
}

fn make_shapes(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut ball = Builder::default();
    burr(&mut ball, Vec3::ZERO, 0.13);
    // At the tip, streaming back.
    let mut fire = Builder::default();
    let tip = Vec3::NEG_Z * 0.55;
    flame(&mut fire, tip, 0.10);
    fire.limb(
        tip,
        Vec3::Z * 0.25,
        [0.09, 0.004],
        Vec3::new(3.0, 0.70, 0.04),
    );
    // Drops that trail behind.
    let mut drops = Builder::default();
    drops.limb(Vec3::ZERO, Vec3::Z * 0.9, [0.08, 0.004], Vec3::ONE);
    commands.insert_resource(Shapes {
        drops: meshes.add(drops.build()),
        fire: meshes.add(fire.build()),
        venom: materials.add(StandardMaterial {
            base_color: Color::srgb(0.38, 0.72, 0.12),
            unlit: true,
            ..default()
        }),
        burning: materials.add(StandardMaterial {
            unlit: true,
            ..default()
        }),
        arrow: meshes.add(arrow()),
        burr: meshes.add(ball.build()),
        rock: meshes.add(rock()),
        material: materials.add(StandardMaterial {
            perceptual_roughness: 0.8,
            ..default()
        }),
    });
}

/// Adds new projectiles after each tick and removes those that have landed.
fn follow_match(
    mut commands: Commands,
    current: Res<Match>,
    shapes: Res<Shapes>,
    flying: Query<(Entity, &Flying)>,
) {
    let mut new: HashMap<u32, &Projectile> =
        current.view().projectiles().map(|p| (p.id, p)).collect();
    for (entity, flying) in &flying {
        if new.remove(&flying.id).is_none() {
            commands.entity(entity).despawn();
        }
    }
    let map = current.0.map();
    for (id, projectile) in new {
        let place = |at: cairnhold_sim::Vec2, above: f32| {
            let (x, y) = (at.x.to_f32(), at.y.to_f32());
            Vec3::new(x, standing_height(map, x, y) + above, -y)
        };
        let is_rock = projectile.is_rock();
        // Engines and giants throw from high up.
        let to = place(projectile.to, CHEST);
        let from = match projectile.faction {
            _ if is_rock => place(projectile.from, 6.0),
            Faction::Valemark => leaves(BOW, place(projectile.from, 0.0), to),
            Faction::HollowCourt => leaves(SLING, place(projectile.from, 0.0), to),
            Faction::Neutral => place(projectile.from, HANDS),
        };
        let shape = match projectile.faction {
            _ if is_rock => &shapes.rock,
            Faction::Valemark | Faction::Neutral => &shapes.arrow,
            Faction::HollowCourt => &shapes.burr,
        };
        let mut shot = commands.spawn((
            Follows,
            Mesh3d(shape.clone()),
            MeshMaterial3d(shapes.material.clone()),
            Transform::from_translation(from),
            NotShadowCaster,
            Flying {
                id,
                from,
                to,
                shot: projectile.shot as f32,
                lands: projectile.lands as f32,
                arc: if is_rock { 0.3 } else { 0.16 },
            },
        ));
        if projectile.is_poisoned() {
            shot.with_child((
                Mesh3d(shapes.drops.clone()),
                MeshMaterial3d(shapes.venom.clone()),
                NotShadowCaster,
            ));
        }
        if projectile.burns() {
            shot.with_child((
                Mesh3d(shapes.fire.clone()),
                MeshMaterial3d(shapes.burning.clone()),
                NotShadowCaster,
            ));
        }
    }
}

/// Where a shot leaves the weapon of an archer who stands here.
fn leaves([ahead, right, high]: [f32; 3], archer: Vec3, to: Vec3) -> Vec3 {
    let way = ((to - archer) * Vec3::new(1.0, 0.0, 1.0)).normalize_or_zero();
    archer + way * ahead + way.cross(Vec3::Y) * right + Vec3::Y * high
}

fn fly(current: Res<Match>, fixed: Res<Time<Fixed>>, mut flying: Query<(&Flying, &mut Transform)>) {
    let ticks = current.0.tick() as f32 + fixed.overstep_fraction();
    for (flying, mut transform) in &mut flying {
        let at = flying.at(ticks);
        // Points along the arc.
        let ahead = flying.at(ticks + 0.5) - flying.at(ticks - 0.5);
        transform.translation = at;
        if let Ok(ahead) = Dir3::new(ahead) {
            transform.look_to(ahead, Vec3::Y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_arrow_starts_at_the_bow() {
        // Uphill, to the north-east.
        let archer = Vec3::new(10.0, 2.0, 10.0);
        let from = leaves(BOW, archer, Vec3::new(40.0, 8.0, -20.0));
        let [ahead, _, high] = BOW;
        let expected = Vec3::new(
            10.0 + ahead / 2f32.sqrt(),
            2.0 + high,
            10.0 - ahead / 2f32.sqrt(),
        );
        assert!(from.distance(expected) < 1e-4, "{from}");
    }

    #[test]
    fn a_burr_starts_at_the_sling() {
        // To the north, so that right is east, and then to the east.
        let [ahead, right, high] = SLING;
        let slinger = Vec3::new(10.0, 2.0, 10.0);
        let from = leaves(SLING, slinger, Vec3::new(10.0, 1.0, -20.0));
        let expected = slinger + Vec3::new(right, high, -ahead);
        assert!(from.distance(expected) < 1e-4, "{from}");
        let from = leaves(SLING, slinger, Vec3::new(40.0, 1.0, 10.0));
        let expected = slinger + Vec3::new(ahead, high, right);
        assert!(from.distance(expected) < 1e-4, "{from}");
    }

    #[test]
    fn flies_in_an_arc_from_the_archer_to_the_mark() {
        let flying = Flying {
            id: 0,
            from: Vec3::new(0.0, 1.0, 0.0),
            to: Vec3::new(30.0, 1.0, 0.0),
            shot: 100.0,
            lands: 120.0,
            arc: 0.16,
        };
        assert_eq!(flying.at(90.0), flying.from);
        assert_eq!(flying.at(130.0), flying.to);
        let middle = flying.at(110.0);
        assert_eq!(middle.x, 15.0);
        assert!(middle.y > 4.0, "{middle}");
    }
}
