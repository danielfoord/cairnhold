//! Draws what lies between the players: the flags of outposts, and chests.

use std::collections::HashSet;

use bevy::prelude::*;
use cairnhold_sim::{BuildingId, Faction};

use crate::{
    Match,
    buildings::stand,
    loading::{MakeWorld, world_made},
    models,
    terrain::drawn_height,
};

pub struct NeutralPlugin;

#[derive(Resource)]
struct Shapes {
    /// For each side that can have an outpost.
    flags: Vec<(Faction, Handle<Mesh>)>,
    chest: Handle<Mesh>,
    material: Handle<StandardMaterial>,
}

/// The flag of whoever has an outpost.
#[derive(Component)]
struct Flag(BuildingId, Faction);

#[derive(Component)]
struct DrawnChest(u32);

impl Plugin for NeutralPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(MakeWorld, make_shapes)
            .add_systems(Update, (draw_flags, draw_chests).run_if(world_made));
    }
}

fn make_shapes(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let sides = [Faction::Valemark, Faction::HollowCourt];
    commands.insert_resource(Shapes {
        flags: sides
            .map(|side| (side, meshes.add(models::outpost_flag(side))))
            .into(),
        chest: meshes.add(models::chest()),
        material: materials.add(StandardMaterial {
            perceptual_roughness: 0.9,
            // Flags show from both sides.
            cull_mode: None,
            ..default()
        }),
    });
}

/// Hangs out the right flag, as far as the player knows who has an outpost.
fn draw_flags(
    mut commands: Commands,
    current: Res<Match>,
    shapes: Option<Res<Shapes>>,
    drawn: Query<(Entity, &Flag)>,
) {
    let Some(shapes) = shapes else { return };
    let sim = &current.0;
    let mut wanted = Vec::new();
    for building in current.view().buildings() {
        let owner = sim.player(building.owner()).map(|player| player.faction);
        if let Some(side) = owner.filter(|_| building.stats().outpost.is_some()) {
            wanted.push((building, side));
        }
    }
    let mut there = HashSet::new();
    for (entity, &Flag(id, side)) in &drawn {
        if wanted.iter().any(|(b, now)| (b.id(), *now) == (id, side)) {
            there.insert(id);
        } else {
            commands.entity(entity).despawn();
        }
    }
    for (building, side) in wanted {
        let shape = shapes.flags.iter().find(|(of, _)| *of == side);
        let Some((_, shape)) = shape.filter(|_| !there.contains(&building.id())) else {
            continue;
        };
        commands.spawn((
            Flag(building.id(), side),
            Mesh3d(shape.clone()),
            MeshMaterial3d(shapes.material.clone()),
            stand(sim.map(), building.stats(), building.site()),
        ));
    }
}

fn draw_chests(
    mut commands: Commands,
    current: Res<Match>,
    shapes: Option<Res<Shapes>>,
    drawn: Query<(Entity, &DrawnChest)>,
) {
    let Some(shapes) = shapes else { return };
    let mut there = HashSet::new();
    for (entity, chest) in &drawn {
        if current.view().chests().any(|now| now.id == chest.0) {
            there.insert(chest.0);
        } else {
            commands.entity(entity).despawn();
        }
    }
    for chest in current.view().chests().filter(|c| !there.contains(&c.id)) {
        let (x, y) = (chest.at.x.to_f32(), chest.at.y.to_f32());
        let height = drawn_height(current.0.map(), x, y);
        commands.spawn((
            DrawnChest(chest.id),
            Mesh3d(shapes.chest.clone()),
            MeshMaterial3d(shapes.material.clone()),
            Transform::from_xyz(x, height, -y)
                .with_rotation(Quat::from_rotation_y(chest.id as f32 * 1.9)),
        ));
    }
}
