//! Draws buildings, and lets the player place them.

use std::collections::BTreeMap;
use std::f32::consts::FRAC_PI_2;

use bevy::{
    light::NotShadowCaster,
    picking::hover::Hovered,
    prelude::*,
    ui_widgets::{Activate, Button},
    window::PrimaryWindow,
};
use cairnhold_sim::{BuildingId, BuildingStats, Claim, Command, Income, Map, Site};

use crate::{
    Match,
    loading::{MakeWorld, loaded},
    menu::{EDGE, FAINT, Menu, PANEL, TEXT, button_look, label, playing},
    models,
    selection::{PLAYER, ground_under},
    terrain::{drawn_height, point},
};

pub const GOLD: Color = Color::srgb(1.0, 0.80, 0.36);
pub const WARNING: Color = Color::srgb(1.0, 0.62, 0.52);

pub struct BuildingsPlugin {
    /// Start with this kind of building ready to place.
    pub placing: Option<String>,
}

/// What the player is about to place.
#[derive(Resource, Default)]
pub struct Placing(Option<Plan>);

struct Plan {
    kind: String,
    turns: u8,
}

#[derive(Component)]
struct DrawnBuilding(BuildingId);

/// The building that follows the pointer.
#[derive(Component)]
struct Preview;

/// Says why a building can't be placed, or what it would earn.
#[derive(Component)]
struct Reason;

#[derive(Component)]
struct Money;

/// The price on a button.
#[derive(Component)]
struct Price(u32);

#[derive(Component)]
struct BuildList;

#[derive(Component)]
struct Choice(String);

#[derive(Resource)]
struct Looks {
    shapes: BTreeMap<String, Handle<Mesh>>,
    solid: Handle<StandardMaterial>,
    /// For those that have lost half their health.
    battered: Handle<StandardMaterial>,
    allowed: Handle<StandardMaterial>,
    refused: Handle<StandardMaterial>,
}

impl Plugin for BuildingsPlugin {
    fn build(&self, app: &mut App) {
        let plan = self.placing.clone().map(|kind| Plan { kind, turns: 0 });
        app.insert_resource(Placing(plan))
            .add_observer(choose)
            .add_systems(MakeWorld, (make_looks, draw_buildings).chain())
            .add_systems(Startup, add_list)
            .add_systems(
                Update,
                (
                    draw_buildings.run_if(resource_exists::<Looks>),
                    sink,
                    write_money,
                ),
            )
            // After the selection has had its clicks, so that the click that places
            // a building doesn't also clear the selection.
            .add_systems(
                PostUpdate,
                place
                    .run_if(resource_exists::<Menu>.and_then(loaded))
                    .before(TransformSystems::Propagate),
            );
    }
}

/// A run condition: clicks and keys are for placing a building.
pub fn placing(placing: Res<Placing>) -> bool {
    placing.0.is_some()
}

fn make_looks(
    mut commands: Commands,
    current: Res<Match>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let kinds = current.0.data().buildings.iter();
    let shapes = kinds
        .filter_map(|(kind, stats)| {
            let shape = models::building(kind, stats)?;
            Some((kind.clone(), meshes.add(shape)))
        })
        .collect();
    let mut ghost = |color: Color| {
        materials.add(StandardMaterial {
            base_color: color,
            emissive: color.to_linear() * 0.35,
            alpha_mode: AlphaMode::Blend,
            ..default()
        })
    };
    let (allowed, refused) = (
        ghost(Color::srgba(0.55, 1.0, 0.85, 0.72)),
        ghost(Color::srgba(1.0, 0.22, 0.16, 0.72)),
    );
    commands.insert_resource(Looks {
        shapes,
        allowed,
        refused,
        battered: materials.add(StandardMaterial {
            base_color: Color::srgb(0.48, 0.43, 0.40),
            perceptual_roughness: 1.0,
            cull_mode: None,
            ..default()
        }),
        solid: materials.add(StandardMaterial {
            perceptual_roughness: 0.9,
            // Banners show from both sides.
            cull_mode: None,
            ..default()
        }),
    });
}

/// Height of the highest ground under a building.
pub fn height_of(map: &Map, stats: &BuildingStats, site: Site) -> f32 {
    let corners = site.extent(stats.size);
    (0..=corners.1)
        .flat_map(|y| (0..=corners.0).map(move |x| (x, y)))
        .map(|(x, y)| {
            let corner =
                [site.corner.x + x, site.corner.y + y].map(|n| n * cairnhold_sim::CELL_SIZE);
            drawn_height(map, corner[0] as f32, corner[1] as f32)
        })
        .fold(f32::MIN, f32::max)
}

/// Where a building stands: on the highest ground under it, with its footings in
/// the rest.
fn stand(map: &Map, stats: &BuildingStats, site: Site) -> Transform {
    let height = height_of(map, stats, site);
    let middle = site.middle(stats.size);
    Transform::from_xyz(middle.x.to_f32(), height, -middle.y.to_f32())
        .with_rotation(Quat::from_rotation_y(f32::from(site.turns) * FRAC_PI_2))
}

/// Keeps what is drawn the same as what stands in the match.
fn draw_buildings(
    mut commands: Commands,
    current: Res<Match>,
    looks: Res<Looks>,
    mut drawn: Query<(
        Entity,
        &DrawnBuilding,
        &mut Transform,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
) {
    let mut seen = Vec::new();
    for (entity, building, mut transform, mut material) in &mut drawn {
        let Some(building) = current.view().building(building.0) else {
            // It sinks into the ground.
            commands
                .entity(entity)
                .remove::<DrawnBuilding>()
                .insert(Falling(1.0));
            continue;
        };
        let half =
            building.is_damaged() && building.health() + building.health() < building.full_health();
        let look = if half { &looks.battered } else { &looks.solid };
        if material.0 != *look {
            material.0 = look.clone();
        }
        seen.push(building.id());
        let progress = building.progress().to_f32();
        // It rises out of the ground.
        if transform.scale.y != progress.max(0.04) {
            transform.scale.y = progress.max(0.04);
        }
    }
    for building in current.view().buildings() {
        let shape = looks.shapes.get(building.kind());
        let Some(shape) = shape.filter(|_| !seen.contains(&building.id())) else {
            continue;
        };
        let mut transform = stand(current.0.map(), building.stats(), building.site());
        transform.scale.y = building.progress().to_f32().max(0.04);
        commands.spawn((
            DrawnBuilding(building.id()),
            Mesh3d(shape.clone()),
            MeshMaterial3d(looks.solid.clone()),
            transform,
        ));
    }
}

/// How much of a fallen building still shows.
#[derive(Component)]
struct Falling(f32);

fn sink(
    mut commands: Commands,
    time: Res<Time>,
    mut falling: Query<(Entity, &mut Falling, &mut Transform)>,
) {
    for (entity, mut left, mut transform) in &mut falling {
        left.0 -= time.delta_secs() / 1.4;
        if left.0 <= 0.0 {
            commands.entity(entity).despawn();
        } else {
            // Faster and faster, leaning over.
            transform.scale.y = 1.0 - (1.0 - left.0).powi(2);
            transform.rotate_local_z(time.delta_secs() * 0.09);
        }
    }
}

/// Shows what the player can build, on the right.
fn add_list(mut commands: Commands, current: Res<Match>, menu: Option<Res<Menu>>) {
    let faction = current.0.player(PLAYER).map(|player| player.faction);
    if menu.is_none() || faction.is_none() {
        return;
    }
    let mut own: Vec<(&String, &BuildingStats)> = current
        .0
        .data()
        .buildings
        .iter()
        .filter(|(_, stats)| Some(stats.faction) == faction)
        .collect();
    own.sort_by_key(|(_, stats)| (stats.cost, &stats.name));
    let list = (
        BuildList,
        Node {
            position_type: PositionType::Absolute,
            top: px(10),
            right: px(10),
            width: px(200),
            flex_direction: FlexDirection::Column,
            row_gap: px(5),
            padding: UiRect::all(px(10)),
            border: UiRect::all(px(1)),
            ..default()
        },
        BackgroundColor(PANEL),
        BorderColor::all(EDGE),
        GlobalZIndex(20),
    );
    commands.spawn(list).with_children(|list| {
        list.spawn((Money, label("", 20.0, GOLD)));
        list.spawn(label("Build", 16.0, TEXT));
        for (kind, stats) in own {
            list.spawn((
                Choice(kind.clone()),
                button_look(percent(100), JustifyContent::SpaceBetween),
                children![
                    label(&stats.name, 14.0, TEXT),
                    (
                        Price(stats.cost),
                        label(&stats.cost.to_string(), 14.0, FAINT)
                    )
                ],
            ));
        }
        list.spawn(label("R turns it, Esc cancels", 12.0, FAINT));
    });
    commands.spawn((
        Reason,
        label("", 15.0, WARNING),
        TextShadow::default(),
        Node {
            position_type: PositionType::Absolute,
            ..default()
        },
        GlobalZIndex(19),
    ));
}

/// Shows the player's money, the size of their army, and which prices are more than that.
fn write_money(
    current: Res<Match>,
    mut money: Query<&mut Text, With<Money>>,
    mut prices: Query<(&Price, &mut TextColor)>,
) {
    let own = current.0.money(PLAYER);
    for mut text in &mut money {
        let points = current.0.command_points(PLAYER);
        let shown = format!("Money {own}\nArmy {}/{}", points.used, points.allowed);
        if text.0 != shown {
            text.0 = shown;
        }
    }
    for (price, mut color) in &mut prices {
        color.set_if_neq(TextColor(if price.0 > own { WARNING } else { FAINT }));
    }
}

fn choose(click: On<Activate>, choices: Query<&Choice>, mut placing: ResMut<Placing>) {
    if let Ok(Choice(kind)) = choices.get(click.entity) {
        let turns = placing.0.as_ref().map_or(0, |plan| plan.turns);
        let kind = kind.clone();
        placing.0 = Some(Plan { kind, turns });
    }
}

/// Moves the preview with the pointer, and places the building on a click.
fn place(
    mut commands: Commands,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    menu: Res<Menu>,
    hovered: Query<&Hovered, With<Button>>,
    looks: Res<Looks>,
    previews: Query<Entity, With<Preview>>,
    reason: Single<(&mut Text, &mut TextColor, &mut Node), With<Reason>>,
    mut current: ResMut<Match>,
    mut placing: ResMut<Placing>,
) {
    for preview in &previews {
        commands.entity(preview).despawn();
    }
    let (mut text, mut color, mut node) = reason.into_inner();
    text.0.clear();
    if !playing(menu, hovered) {
        return;
    }
    if keys.just_pressed(KeyCode::Escape) || buttons.just_pressed(MouseButton::Right) {
        placing.0 = None;
    }
    let Some(plan) = &mut placing.0 else { return };
    if keys.just_pressed(KeyCode::KeyR) {
        plan.turns = (plan.turns + 1) % 4;
    }
    let Some(stats) = current.0.data().buildings.get(&plan.kind) else {
        return;
    };
    let pointer = window.cursor_position().unwrap_or(window.size() / 2.0);
    let (camera, eye) = *camera;
    let Ok(ray) = camera.viewport_to_world(eye, pointer) else {
        return;
    };
    let Some(at) = ground_under(current.0.map(), ray) else {
        return;
    };
    let site = Site::around(point(at.x, at.y), stats.size, plan.turns);
    let answer = current.0.can_build(PLAYER, &plan.kind, site);
    let earns = stats.income.zip(current.0.would_claim(&plan.kind, site));
    (text.0, color.0) = match (answer, earns) {
        (Err(refusal), _) => (refusal.to_string(), WARNING),
        (Ok(()), Some((income, claim))) => (earning(income, claim), GOLD),
        (Ok(()), None) => (String::new(), GOLD),
    };
    node.left = px(pointer.x + 18.0);
    node.top = px(pointer.y + 14.0);
    if let Some(shape) = looks.shapes.get(&plan.kind) {
        let look = if answer.is_ok() {
            &looks.allowed
        } else {
            &looks.refused
        };
        commands.spawn((
            Preview,
            Mesh3d(shape.clone()),
            MeshMaterial3d(look.clone()),
            stand(current.0.map(), stats, site),
            NotShadowCaster,
        ));
    }
    if answer.is_ok() && buttons.just_pressed(MouseButton::Left) {
        let kind = plan.kind.clone();
        current.0.order(PLAYER, Command::Build { kind, site });
        // With Shift, more of the same.
        if !keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]) {
            placing.0 = None;
        }
    }
}

/// What a building would earn on the land it gets.
fn earning(income: Income, claim: Claim) -> String {
    format!(
        "+{} every {} s, from {}% of its land",
        claim.of(income.amount),
        income.every.to_f32(),
        claim.percent()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_what_a_farm_would_earn() {
        let sim = crate::first_match();
        let income = sim.data().buildings["millstead"].income.unwrap();
        let claim = Claim {
            got: 60,
            wanted: 80,
        };
        assert_eq!(
            earning(income, claim),
            "+18 every 6 s, from 75% of its land"
        );
    }

    #[test]
    fn each_army_starts_in_front_of_its_fortress() {
        let sim = crate::first_match();
        assert_eq!(sim.buildings().len(), 2);
        for building in sim.buildings() {
            assert!(building.is_finished() && building.stats().haven);
            let own = sim
                .battalions()
                .iter()
                .filter(|b| b.owner() == building.owner());
            for battalion in own {
                let way = battalion.position() - building.position();
                let ahead = way.dot(building.site().facing()).to_f32();
                assert!((8.0..60.0).contains(&ahead), "{ahead} m in front");
            }
        }
    }

    #[test]
    fn buildings_stand_with_their_front_where_the_match_says() {
        let sim = crate::first_match();
        for building in sim.buildings() {
            for turns in 0..4 {
                let site = Site {
                    turns,
                    ..building.site()
                };
                let front = stand(sim.map(), building.stats(), site).rotation * Vec3::Z;
                let facing = site.facing();
                let expected = Vec3::new(facing.x.to_f32(), 0.0, -facing.y.to_f32());
                assert!(front.distance(expected) < 0.01, "{front} for {expected}");
            }
        }
    }
}
