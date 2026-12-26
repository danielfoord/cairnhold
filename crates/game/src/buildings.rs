//! Draws buildings, and lets the player place them.

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::FRAC_PI_2;

use bevy::{light::NotShadowCaster, prelude::*, ui_widgets::Activate, window::PrimaryWindow};
use cairnhold_sim::{
    Building, BuildingId, BuildingStats, Cell, Claim, Command, Income, Map, Refusal, Sim, Site,
    WallPlan,
};

use crate::{
    Match,
    builder::Builder,
    hud::{About, GAP, Interface, RIGHT, about_building, panel, tip_line},
    loading::{MakeWorld, loaded},
    menu::{FAINT, Menu, TEXT, button_in, button_look, label},
    models,
    powers::Aiming,
    selection::{PLAYER, Selection, ground_under, idle_builders},
    terrain::{drawn_height, point},
    walls::{add_piece, draw_rubble, draw_walls, links, wall_cells},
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
    /// Where a wall that is being dragged starts.
    from: Option<Cell>,
}

#[derive(Component)]
struct DrawnBuilding(BuildingId);

/// The building that follows the pointer.
#[derive(Component)]
struct Preview;

/// Says why a building can't be placed, or what it would earn.
#[derive(Component)]
struct Reason;

/// The price on a button.
#[derive(Component)]
struct Price(u32);

#[derive(Component)]
struct BuildList;

/// Selects the next builder with nothing to do.
#[derive(Component)]
pub struct IdleButton;

/// How many of them there are.
#[derive(Component)]
struct IdleCount;

#[derive(Component)]
pub struct Choice(pub String);

#[derive(Resource)]
pub struct Looks {
    shapes: BTreeMap<String, Handle<Mesh>>,
    grille: Handle<Mesh>,
    solid: Handle<StandardMaterial>,
    /// For those that have lost half their health.
    battered: Handle<StandardMaterial>,
    allowed: Handle<StandardMaterial>,
    refused: Handle<StandardMaterial>,
}

impl Plugin for BuildingsPlugin {
    fn build(&self, app: &mut App) {
        let plan = self.placing.clone().map(|kind| Plan {
            kind,
            turns: 0,
            from: None,
        });
        app.insert_resource(Placing(plan))
            .add_observer(choose)
            .add_observer(pick_idle)
            .add_systems(
                MakeWorld,
                (make_looks, (draw_buildings, draw_walls)).chain(),
            )
            .add_systems(Startup, add_list)
            .add_systems(
                Update,
                (
                    (draw_buildings, draw_walls, draw_rubble, move_grilles)
                        .run_if(resource_exists::<Looks>),
                    sink,
                    show_list,
                    color_prices,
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

/// A run condition: clicks and keys are for placing a building or aiming a power.
pub fn placing(placing: Res<Placing>, aiming: Res<Aiming>) -> bool {
    placing.0.is_some() || aiming.0.is_some()
}

impl Placing {
    pub fn stop(&mut self) {
        self.0 = None;
    }
}

impl Looks {
    pub fn of(&self, building: &Building) -> &Handle<StandardMaterial> {
        let half =
            building.is_damaged() && building.health() + building.health() < building.full_health();
        if half { &self.battered } else { &self.solid }
    }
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
        grille: meshes.add(models::grille()),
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
/// What closes a gate.
#[derive(Component)]
struct Grille(BuildingId);

/// Draws up the grilles of gates that somebody is near, and lets the others down.
fn move_grilles(
    time: Res<Time>,
    current: Res<Match>,
    mut grilles: Query<(&Grille, &mut Transform)>,
) {
    /// Metres from the gate.
    const NEAR: f32 = 9.0;
    const DRAWN_UP: f32 = 2.6;
    let view = current.view();
    for (grille, mut transform) in &mut grilles {
        let Some(gate) = view.building(grille.0) else {
            continue;
        };
        let middle = gate.site().middle(gate.stats().size);
        let wanted = gate.is_open()
            && view
                .battalions()
                .filter(|battalion| battalion.owner() == gate.owner())
                .flat_map(|battalion| battalion.soldiers())
                .any(|soldier| (soldier.position - middle).length().to_f32() < NEAR);
        let to = if wanted { DRAWN_UP } else { 0.0 };
        let step = 3.5 * time.delta_secs();
        let now = transform.translation.y;
        if now != to {
            let up = now + (to - now).clamp(-step, step);
            transform.translation.y = up;
            // What is above the gateway is hidden, or it would stick out at the top.
            transform.scale.y = 1.0 - up / models::GRILLE;
        }
    }
}

pub fn stand(map: &Map, stats: &BuildingStats, site: Site) -> Transform {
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
        let look = looks.of(building);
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
        let mut drawn = commands.spawn((
            DrawnBuilding(building.id()),
            Mesh3d(shape.clone()),
            MeshMaterial3d(looks.solid.clone()),
            transform,
        ));
        if building.stats().gate {
            drawn.with_child((
                Grille(building.id()),
                Mesh3d(looks.grille.clone()),
                MeshMaterial3d(looks.solid.clone()),
                Transform::default(),
            ));
        }
    }
}

/// How much of a fallen building still shows.
#[derive(Component)]
pub struct Falling(pub f32);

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
        .filter(|(_, stats)| Some(stats.faction) == faction && !stats.raised)
        .collect();
    own.sort_by_key(|(_, stats)| (stats.cost, &stats.name));
    let list = (
        BuildList,
        panel(Node {
            position_type: PositionType::Absolute,
            bottom: px(GAP),
            right: px(GAP),
            width: px(RIGHT),
            ..default()
        }),
    );
    commands.spawn((
        IdleButton,
        About("Selects the next one, who can then build. Key: B.".into()),
        button_in(Node {
            position_type: PositionType::Absolute,
            bottom: px(GAP),
            right: px(GAP),
            width: px(RIGHT),
            height: px(34),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        }),
        children![(IdleCount, label("", 14.0, TEXT))],
    ));
    commands.spawn(list).with_children(|list| {
        list.spawn(label("Build", 16.0, TEXT));
        for (kind, stats) in own {
            list.spawn((
                Choice(kind.clone()),
                About(about_building(current.0.data(), stats)),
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
        let tip = "Click one, then where it goes. R turns it, Esc cancels.";
        list.spawn(tip_line(tip));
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

/// The build list shows when builders are selected, and the way to them when nothing is.
fn show_list(
    current: Res<Match>,
    selection: Res<Selection>,
    placing: Res<Placing>,
    mut lists: Query<&mut Visibility, (With<BuildList>, Without<IdleButton>)>,
    mut buttons: Query<&mut Visibility, With<IdleButton>>,
    mut counts: Query<&mut Text, With<IdleCount>>,
) {
    let shown = |shows: bool| {
        if shows {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        }
    };
    let builds = placing.0.is_some() || !selection.builders(&current.0).is_empty();
    for mut visibility in &mut lists {
        visibility.set_if_neq(shown(builds));
    }
    for mut visibility in &mut buttons {
        visibility.set_if_neq(shown(selection.is_empty() && !builds));
    }
    let idle = idle_builders(&current.0).count();
    for mut text in &mut counts {
        text.set_if_neq(Text(format!("Idle builders: {idle}")));
    }
}

fn pick_idle(
    click: On<Activate>,
    buttons: Query<&IdleButton>,
    current: Res<Match>,
    mut selection: ResMut<Selection>,
) {
    if buttons.contains(click.entity) {
        selection.next_idle(&current.0);
    }
}

/// Shows which prices are more than the player has.
fn color_prices(current: Res<Match>, mut prices: Query<(&Price, &mut TextColor)>) {
    let own = current.0.money(PLAYER);
    for (price, mut color) in &mut prices {
        color.set_if_neq(TextColor(if price.0 > own { WARNING } else { FAINT }));
    }
}

fn choose(
    click: On<Activate>,
    choices: Query<&Choice>,
    mut placing: ResMut<Placing>,
    mut aiming: ResMut<Aiming>,
) {
    if let Ok(Choice(kind)) = choices.get(click.entity) {
        aiming.0 = None;
        let turns = placing.0.as_ref().map_or(0, |plan| plan.turns);
        let kind = kind.clone();
        placing.0 = Some(Plan {
            kind,
            turns,
            from: None,
        });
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
    interface: Interface,
    looks: Res<Looks>,
    mut meshes: ResMut<Assets<Mesh>>,
    scale: Res<UiScale>,
    previews: Query<Entity, With<Preview>>,
    reason: Single<(&mut Text, &mut TextColor, &mut Node), With<Reason>>,
    mut current: ResMut<Match>,
    mut placing: ResMut<Placing>,
    selection: Res<Selection>,
) {
    for preview in &previews {
        commands.entity(preview).despawn();
    }
    let (mut text, mut color, mut node) = reason.into_inner();
    text.0.clear();
    if menu.is_open() {
        return;
    }
    if keys.just_pressed(KeyCode::Escape) || buttons.just_pressed(MouseButton::Right) {
        placing.0 = None;
    }
    let Some(plan) = &mut placing.0 else { return };
    if keys.just_pressed(KeyCode::KeyR) {
        plan.turns = (plan.turns + 1) % 4;
    }
    if interface.is_under_pointer() {
        return;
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
    let beside = pointer / scale.0 + Vec2::new(18.0, 14.0);
    node.left = px(beside.x);
    node.top = px(beside.y);
    if stats.wall {
        let to = Cell::containing(point(at.x, at.y));
        if buttons.just_pressed(MouseButton::Left) {
            plan.from = Some(to);
        }
        let from = plan.from.unwrap_or(to);
        let wall = current.0.plan_wall(PLAYER, &plan.kind, from, to);
        let short = wall.cost > current.0.money(PLAYER);
        text.0 = about_wall(&wall, short);
        color.0 = if short { WARNING } else { GOLD };
        for (fits, look) in [(true, &looks.allowed), (false, &looks.refused)] {
            let fits = |fine: bool| (fine && !short) == fits;
            if let Some(shape) = wall_preview(&current.0, &wall, fits) {
                commands.spawn((
                    Preview,
                    Mesh3d(meshes.add(shape)),
                    MeshMaterial3d(look.clone()),
                    NotShadowCaster,
                ));
            }
        }
        if buttons.just_released(MouseButton::Left) && plan.from.is_some() {
            let kind = plan.kind.clone();
            current
                .0
                .order(PLAYER, Command::BuildWall { kind, from, to });
            plan.from = None;
            // With Shift, the next one starts anywhere.
            if !keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]) {
                placing.0 = None;
            }
        } else if !buttons.pressed(MouseButton::Left) {
            // The button was let go over a panel.
            plan.from = None;
        }
        return;
    }
    let at = point(at.x, at.y);
    let gate = current.0.gate_site(PLAYER, &plan.kind, at);
    let in_wall = gate.or_else(|| current.0.stairs_site(PLAYER, &plan.kind, at));
    let site = in_wall.unwrap_or(Site::around(at, stats.size, plan.turns));
    let answer = current.0.can_build(PLAYER, &plan.kind, site);
    let earns = stats.income.zip(current.0.would_claim(&plan.kind, site));
    (text.0, color.0) = match (answer, earns) {
        (Err(refusal), _) => (refusal.to_string(), WARNING),
        (Ok(()), Some((income, claim))) => {
            let share = current.0.share_with_another(PLAYER);
            (earning(income, claim, share), GOLD)
        }
        (Ok(()), None) => (String::new(), GOLD),
    };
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
        let order = Command::Build {
            builders: selection.builders(&current.0),
            kind: plan.kind.clone(),
            site,
        };
        current.0.order(PLAYER, order);
        // With Shift, more of the same.
        if !keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]) {
            placing.0 = None;
        }
    }
}

/// What a wall costs, and what is in its way.
fn about_wall(wall: &WallPlan, too_expensive: bool) -> String {
    let mut text = match wall.standing().count() {
        0 => String::new(),
        1 => format!("1 piece: {}", wall.cost),
        many => format!("{many} pieces: {}", wall.cost),
    };
    let obstacle = wall.pieces.iter().find_map(|(_, answer)| answer.err());
    let obstacle = obstacle.or(too_expensive.then_some(Refusal::TooExpensive));
    if let Some(obstacle) = obstacle {
        if !text.is_empty() {
            text += "\n";
        }
        text += &obstacle.to_string();
    }
    text
}

/// The pieces of a planned wall that can stand, or those that can't.
fn wall_preview(sim: &Sim, wall: &WallPlan, wanted: impl Fn(bool) -> bool) -> Option<Mesh> {
    let mut own = wall_cells(sim.buildings().iter());
    own.retain(|_, owner| *owner == PLAYER);
    let planned: BTreeSet<_> = wall
        .pieces
        .iter()
        .map(|(cell, _)| (cell.x, cell.y))
        .collect();
    let mut f = Builder::default();
    for &(cell, answer) in &wall.pieces {
        if wanted(answer.is_ok()) && sim.map().contains(cell) {
            let is_wall = |at| own.contains_key(&at) || planned.contains(&at);
            add_piece(&mut f, sim.map(), cell, links(cell, is_wall), Vec3::ZERO);
        }
    }
    (!f.positions.is_empty()).then(|| f.build())
}

/// What a farm would earn on the land it gets. Each earns a smaller share, in percent,
/// if there are many.
fn earning(income: Income, claim: Claim, share: u32) -> String {
    format!(
        "+{} every {} s, from {}% of its land",
        claim.of(income.amount * share) / 100,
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
            earning(income, claim, 100),
            "+18 every 6 s, from 75% of its land"
        );
        assert!(earning(income, claim, 66).starts_with("+12 every 6 s"));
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
