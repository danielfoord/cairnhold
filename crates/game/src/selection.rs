//! Choosing battalions and sending them places.

use std::collections::BTreeSet;

use bevy::{light::NotShadowCaster, prelude::*, window::PrimaryWindow};
use cairnhold_sim::{
    Battalion, BattalionId, BuildingId, Command, Destination, Map, PlayerId, Rally, Sim, Stance,
};

use crate::{
    Match,
    builder::Builder,
    buildings::placing,
    loading::loaded,
    menu::{Menu, playing},
    soldiers::Drawn,
    terrain::{drawn_height, point},
    training::building_under,
};

/// The player at this computer.
pub const PLAYER: PlayerId = PlayerId(0);

/// Pixels the pointer must move before a click becomes a drag.
const DRAG: f32 = 6.0;
/// Pixels from a soldier within which a click still counts.
const REACH: f32 = 34.0;
/// Seconds that the mark on the ground stays after an order.
const MARK_TIME: f32 = 0.7;

pub struct SelectionPlugin {
    /// Start with all of the player's battalions selected.
    pub all: bool,
    /// Start with the first building of this kind selected.
    pub building: Option<String>,
}

#[derive(Resource, Default)]
pub struct Selection {
    chosen: BTreeSet<BattalionId>,
    /// One of the player's buildings, when no battalions are chosen.
    building: Option<BuildingId>,
    groups: [BTreeSet<BattalionId>; 10],
}

/// Where the pointer was when each button went down.
#[derive(Resource, Default)]
struct Presses {
    select: Option<Vec2>,
    order: Option<Vec2>,
}

#[derive(Component)]
struct Ring;

#[derive(Component)]
struct SelectionBox;

/// Says what is selected.
#[derive(Component)]
struct Description;

#[derive(Component)]
struct OrderMark(Timer);

#[derive(Resource)]
pub struct MarkLook {
    ring: Handle<Mesh>,
    pub selected: Handle<StandardMaterial>,
    ordered: Handle<StandardMaterial>,
    attack: Handle<StandardMaterial>,
}

impl Plugin for SelectionPlugin {
    fn build(&self, app: &mut App) {
        let mut selection = Selection::default();
        if self.all {
            let battalions = app.world().resource::<Match>().0.battalions();
            let own = battalions.iter().filter(|b| b.owner() == PLAYER);
            selection.chosen = own.map(|b| b.id()).collect();
        }
        if let Some(kind) = &self.building {
            let buildings = app.world().resource::<Match>().0.buildings();
            let mut own = buildings.iter().filter(|b| b.owner() == PLAYER);
            selection.building = own.find(|b| b.kind() == kind).map(|b| b.id());
        }
        app.insert_resource(selection)
            .init_resource::<Presses>()
            .add_systems(Startup, setup)
            .add_systems(
                Update,
                (
                    (select, use_groups, order, set_stance).run_if(
                        resource_exists::<Menu>
                            .and_then(loaded)
                            .and_then(playing)
                            .and_then(not(placing)),
                    ),
                    show_box,
                    describe,
                    add_rings,
                    show_rings,
                    fade_marks,
                )
                    .chain(),
            );
    }
}

impl Selection {
    #[cfg(test)]
    pub fn of(battalions: impl IntoIterator<Item = BattalionId>) -> Self {
        Self {
            chosen: battalions.into_iter().collect(),
            ..default()
        }
    }

    pub fn battalions(&self) -> &BTreeSet<BattalionId> {
        &self.chosen
    }

    pub fn building(&self) -> Option<BuildingId> {
        self.building
    }

    /// Replaces the selection. When adding, picks what isn't chosen yet; if all of
    /// it is, takes it out instead.
    fn pick(&mut self, picked: BTreeSet<BattalionId>, adding: bool) {
        if !adding {
            self.chosen = picked;
        } else if picked.is_subset(&self.chosen) {
            self.chosen.retain(|id| !picked.contains(id));
        } else {
            self.chosen.extend(picked);
        }
    }

    fn save_group(&mut self, number: usize) {
        self.groups[number] = self.chosen.clone();
    }

    /// Selects a group. An empty group changes nothing.
    fn recall_group(&mut self, number: usize) {
        if !self.groups[number].is_empty() {
            self.building = None;
            self.chosen = self.groups[number].clone();
        }
    }
}

/// The battalion with the soldier nearest to a click.
fn at_click(
    click: Vec2,
    soldiers: impl Iterator<Item = (BattalionId, Vec2)>,
) -> Option<BattalionId> {
    soldiers
        .map(|(id, at)| (id, at.distance(click)))
        .filter(|&(_, distance)| distance < REACH)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(id, _)| id)
}

/// Every battalion with a soldier in the box.
fn in_box(
    area: Rect,
    soldiers: impl Iterator<Item = (BattalionId, Vec2)>,
) -> BTreeSet<BattalionId> {
    soldiers
        .filter(|&(_, at)| area.contains(at))
        .map(|(id, _)| id)
        .collect()
}

/// Where a line of sight meets the ground, in metres east and north.
pub fn ground_under(map: &Map, ray: Ray3d) -> Option<Vec2> {
    const STEP: f32 = 0.5;
    let above = |distance: f32| {
        let p = ray.get_point(distance);
        // Clicks on the river land on its surface, not its bed.
        p.y - drawn_height(map, p.x, -p.z).max(0.0)
    };
    let below = (1..800)
        .map(|i| i as f32 * STEP)
        .find(|&distance| above(distance) < 0.0)?;
    let (mut near, mut far) = (below - STEP, below);
    for _ in 0..8 {
        let middle = (near + far) / 2.0;
        if above(middle) < 0.0 {
            far = middle;
        } else {
            near = middle;
        }
    }
    let p = ray.get_point(far);
    Some(Vec2::new(p.x, -p.z))
}

fn select(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    drawn: Query<(&Drawn, &GlobalTransform)>,
    current: Res<Match>,
    mut presses: ResMut<Presses>,
    mut selection: ResMut<Selection>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        selection.chosen.clear();
        selection.building = None;
        presses.select = None;
    }
    let Some(pointer) = window.cursor_position() else {
        return;
    };
    if buttons.just_pressed(MouseButton::Left) {
        presses.select = Some(pointer);
    }
    if !buttons.just_released(MouseButton::Left) {
        return;
    }
    let Some(start) = presses.select.take() else {
        return;
    };
    let (camera, eye) = *camera;
    let soldiers = drawn.iter().filter_map(|(drawn, transform)| {
        let owner = current.0.battalion(drawn.battalion)?.owner();
        let chest = transform.translation() + Vec3::Y;
        let at = camera.world_to_viewport(eye, chest).ok()?;
        (owner == PLAYER).then_some((drawn.battalion, at))
    });
    let picked = if start.distance(pointer) < DRAG {
        at_click(pointer, soldiers).into_iter().collect()
    } else {
        in_box(Rect::from_corners(start, pointer), soldiers)
    };
    let adding = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    selection.building = None;
    if picked.is_empty() && !adding && start.distance(pointer) < DRAG {
        let ray = camera.viewport_to_world(eye, pointer).ok();
        selection.building = ray.and_then(|ray| building_under(&current.0, ray, true));
    }
    selection.pick(picked, adding);
}

fn use_groups(keys: Res<ButtonInput<KeyCode>>, mut selection: ResMut<Selection>) {
    const DIGITS: [KeyCode; 10] = [
        KeyCode::Digit0,
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
    let saving = keys.any_pressed([
        KeyCode::ControlLeft,
        KeyCode::ControlRight,
        KeyCode::SuperLeft,
        KeyCode::SuperRight,
    ]);
    for (number, key) in DIGITS.into_iter().enumerate() {
        if keys.just_pressed(key) {
            if saving {
                selection.save_group(number);
            } else {
                selection.recall_group(number);
            }
        }
    }
}

/// Right click sends the selection somewhere, or after an enemy. Dragging sets
/// which way to face. With Alt, it fights the enemies it meets on the way.
fn order(
    mut commands: Commands,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    look: Res<MarkLook>,
    drawn: Query<(&Drawn, &GlobalTransform)>,
    selection: Res<Selection>,
    mut presses: ResMut<Presses>,
    mut current: ResMut<Match>,
) {
    let Some(pointer) = window.cursor_position() else {
        return;
    };
    if buttons.just_pressed(MouseButton::Right) {
        presses.order = Some(pointer);
    }
    if !buttons.just_released(MouseButton::Right) {
        return;
    }
    let Some(start) = presses.order.take() else {
        return;
    };
    let (camera, eye) = *camera;
    if let Some(building) = selection.building {
        let own = drawn.iter().filter_map(|(drawn, transform)| {
            let owner = current.0.battalion(drawn.battalion)?.owner();
            let chest = transform.translation() + Vec3::Y;
            let at = camera.world_to_viewport(eye, chest).ok()?;
            (owner == PLAYER).then_some((drawn.battalion, at))
        });
        let place = || {
            let ray = camera.viewport_to_world(eye, pointer).ok()?;
            let at = ground_under(current.0.map(), ray)?;
            Some(Rally::To(point(at.x, at.y)))
        };
        if let Some(rally) = at_click(pointer, own).map(Rally::Join).or_else(place) {
            current
                .0
                .order(PLAYER, Command::SetRally { building, rally });
        }
        return;
    }
    if selection.chosen.is_empty() {
        return;
    }
    let enemies = drawn.iter().filter_map(|(drawn, transform)| {
        let owner = current.0.battalion(drawn.battalion)?.owner();
        let chest = transform.translation() + Vec3::Y;
        let at = camera.world_to_viewport(eye, chest).ok()?;
        (owner != PLAYER).then_some((drawn.battalion, at))
    });
    if start.distance(pointer) < DRAG
        && let Some(target) = at_click(pointer, enemies)
    {
        let battalions = selection.chosen.iter().copied().collect();
        current
            .0
            .order(PLAYER, Command::Attack { battalions, target });
        return;
    }
    let walls = camera.viewport_to_world(eye, pointer).ok();
    let walls = walls.and_then(|ray| building_under(&current.0, ray, false));
    if start.distance(pointer) < DRAG
        && let Some(building) = walls
    {
        let battalions = selection.chosen.iter().copied().collect();
        current.0.order(
            PLAYER,
            Command::AttackBuilding {
                battalions,
                building,
            },
        );
        return;
    }
    let ground = |at: Vec2| {
        let ray = camera.viewport_to_world(eye, at).ok()?;
        ground_under(current.0.map(), ray)
    };
    let Some(at) = ground(start) else { return };
    let facing = if start.distance(pointer) < DRAG {
        None
    } else {
        ground(pointer).map(|towards| towards - at)
    };
    let to = Destination {
        at: point(at.x, at.y),
        facing: facing.map(|facing| point(facing.x, facing.y)),
    };
    let height = drawn_height(current.0.map(), at.x, at.y).max(0.0);
    let battalions = selection.chosen.iter().copied().collect();
    let fighting = keys.any_pressed([KeyCode::AltLeft, KeyCode::AltRight]);
    let command = if fighting {
        Command::AttackMove { battalions, to }
    } else {
        Command::Move { battalions, to }
    };
    current.0.order(PLAYER, command);
    commands.spawn((
        Mesh3d(look.ring.clone()),
        MeshMaterial3d(if fighting {
            look.attack.clone()
        } else {
            look.ordered.clone()
        }),
        Transform::from_xyz(at.x, height + 0.15, -at.y),
        NotShadowCaster,
        OrderMark(Timer::from_seconds(MARK_TIME, TimerMode::Once)),
    ));
}

const STANCES: [(KeyCode, Stance); 3] = [
    (KeyCode::KeyZ, Stance::Hold),
    (KeyCode::KeyX, Stance::Defend),
    (KeyCode::KeyC, Stance::Pursue),
];

fn set_stance(
    keys: Res<ButtonInput<KeyCode>>,
    selection: Res<Selection>,
    mut current: ResMut<Match>,
) {
    for (key, stance) in STANCES {
        if keys.just_pressed(key) && !selection.chosen.is_empty() {
            let battalions = selection.chosen.iter().copied().collect();
            current
                .0
                .order(PLAYER, Command::SetStance { battalions, stance });
        }
    }
}

/// Writes what is selected, how many soldiers are left and how they react.
fn describe(
    current: Res<Match>,
    selection: Res<Selection>,
    mut text: Single<&mut Text, With<Description>>,
) {
    let lines: Vec<String> = selection
        .chosen
        .iter()
        .filter_map(|&id| current.0.battalion(id))
        .map(|battalion| description(&current.0, battalion))
        .collect();
    let lines = lines.join("\n");
    if text.0 != lines {
        text.0 = lines;
    }
}

fn description(sim: &Sim, battalion: &Battalion) -> String {
    let stats = battalion.stats();
    let left = battalion.soldiers().len();
    let mood = if battalion.is_routed() {
        "Routed".into()
    } else {
        format!("{:?}", battalion.stance())
    };
    let morale = battalion.morale().to_f32() / battalion.full_morale().to_f32() * 100.0;
    let rank = match battalion.rank() {
        0 => String::new(),
        rank => format!("  rank {rank}"),
    };
    let name = |upgrade: &str| {
        let stats = sim.data().upgrades.get(upgrade);
        stats.map_or(String::new(), |stats| stats.name.clone())
    };
    let mut upgrades: Vec<String> = battalion.upgrades().map(name).collect();
    let awaited = battalion.awaited().map(|upgrade| name(upgrade) + "...");
    upgrades.extend(awaited);
    let upgrades = match upgrades.join(", ") {
        none if none.is_empty() => none,
        some => format!("  {some}"),
    };
    format!(
        "{}  {left}/{}  {morale:.0}% morale{rank}  {mood}{upgrades}",
        stats.name, stats.soldiers
    )
}

/// A flat ring on the ground, about half a metre across.
fn ring() -> Mesh {
    const SIDES: u32 = 28;
    let mut ring = Builder::default();
    for i in 0..=SIDES {
        let angle = i as f32 / SIDES as f32 * std::f32::consts::TAU;
        let out = Vec3::new(angle.cos(), 0.0, angle.sin());
        for radius in [0.40, 0.49] {
            ring.vertex(out * radius, Vec3::Y, [0.0, 0.0], Vec3::ONE);
        }
    }
    for i in 0..SIDES {
        let a = i * 2;
        ring.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
    }
    ring.build()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut glow = |color: Color| {
        materials.add(StandardMaterial {
            base_color: color,
            unlit: true,
            alpha_mode: AlphaMode::Blend,
            cull_mode: None,
            // Drawn over the grass it lies in.
            depth_bias: 200.0,
            ..default()
        })
    };
    commands.insert_resource(MarkLook {
        selected: glow(Color::srgba(0.45, 1.0, 0.90, 0.85)),
        ordered: glow(Color::srgba(1.0, 0.88, 0.45, 0.95)),
        attack: glow(Color::srgba(1.0, 0.35, 0.25, 0.95)),
        ring: meshes.add(ring()),
    });
    commands.spawn((
        Description,
        Text::default(),
        TextFont::from_font_size(16.0),
        TextColor(Color::srgb(0.90, 0.87, 0.76)),
        TextShadow::default(),
        Node {
            position_type: PositionType::Absolute,
            left: px(14),
            bottom: px(12),
            ..default()
        },
    ));
    commands.spawn((
        SelectionBox,
        Node {
            position_type: PositionType::Absolute,
            border: UiRect::all(px(1)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.45, 1.0, 0.90, 0.10)),
        BorderColor::all(Color::srgba(0.60, 1.0, 0.92, 0.9)),
        Visibility::Hidden,
    ));
}

fn show_box(
    presses: Res<Presses>,
    buttons: Option<Res<ButtonInput<MouseButton>>>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    shown: Single<(&mut Node, &mut Visibility), With<SelectionBox>>,
) {
    let (mut node, mut visibility) = shown.into_inner();
    // The settings screen can open in the middle of a drag.
    let held = buttons.is_some_and(|buttons| buttons.pressed(MouseButton::Left));
    let pointer = window
        .filter(|_| held)
        .and_then(|window| window.cursor_position());
    let (Some(start), Some(pointer)) = (presses.select, pointer) else {
        *visibility = Visibility::Hidden;
        return;
    };
    if start.distance(pointer) < DRAG {
        *visibility = Visibility::Hidden;
        return;
    }
    let area = Rect::from_corners(start, pointer);
    node.left = px(area.min.x);
    node.top = px(area.min.y);
    node.width = px(area.width());
    node.height = px(area.height());
    *visibility = Visibility::Visible;
}

fn add_rings(mut commands: Commands, look: Res<MarkLook>, new: Query<Entity, Added<Drawn>>) {
    for soldier in &new {
        commands.entity(soldier).with_child((
            Ring,
            Mesh3d(look.ring.clone()),
            MeshMaterial3d(look.selected.clone()),
            Transform::from_xyz(0.0, 0.08, 0.0),
            Visibility::Hidden,
            NotShadowCaster,
        ));
    }
}

fn show_rings(
    selection: Res<Selection>,
    soldiers: Query<&Drawn>,
    mut rings: Query<(&ChildOf, &mut Visibility), With<Ring>>,
) {
    for (parent, mut visibility) in &mut rings {
        let chosen = soldiers
            .get(parent.parent())
            .is_ok_and(|soldier| selection.chosen.contains(&soldier.battalion));
        visibility.set_if_neq(if chosen {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn fade_marks(
    mut commands: Commands,
    time: Res<Time>,
    mut marks: Query<(Entity, &mut OrderMark, &mut Transform)>,
) {
    for (entity, mut mark, mut transform) in &mut marks {
        if mark.0.tick(time.delta()).is_finished() {
            commands.entity(entity).despawn();
        } else {
            transform.scale = Vec3::splat(0.4 + 3.0 * mark.0.fraction_remaining());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: BattalionId = BattalionId(1);
    const B: BattalionId = BattalionId(2);

    fn soldiers() -> impl Iterator<Item = (BattalionId, Vec2)> {
        [(A, 100.0), (A, 120.0), (B, 140.0), (B, 300.0)]
            .into_iter()
            .map(|(id, x)| (id, Vec2::new(x, 100.0)))
    }

    #[test]
    fn a_click_picks_the_nearest_soldiers_battalion() {
        assert_eq!(at_click(Vec2::new(127.0, 100.0), soldiers()), Some(A));
        assert_eq!(at_click(Vec2::new(133.0, 100.0), soldiers()), Some(B));
        assert_eq!(at_click(Vec2::new(220.0, 100.0), soldiers()), None);
    }

    #[test]
    fn a_box_picks_battalions_that_are_partly_inside() {
        let area = |from, to| Rect::from_corners(Vec2::new(from, 150.0), Vec2::new(to, 50.0));
        assert_eq!(in_box(area(110.0, 125.0), soldiers()), [A].into());
        assert_eq!(in_box(area(400.0, 110.0), soldiers()), [A, B].into());
        assert_eq!(in_box(area(150.0, 250.0), soldiers()), [].into());
    }

    #[test]
    fn adding_takes_out_what_is_already_chosen() {
        let mut selection = Selection::default();
        selection.pick([A].into(), false);
        selection.pick([B].into(), true);
        assert_eq!(selection.chosen, [A, B].into());
        selection.pick([A].into(), true);
        assert_eq!(selection.chosen, [B].into());
        selection.pick([A].into(), false);
        assert_eq!(selection.chosen, [A].into());
    }

    #[test]
    fn groups_come_back_and_empty_ones_change_nothing() {
        let mut selection = Selection::default();
        selection.pick([A].into(), false);
        selection.save_group(3);
        selection.pick([B].into(), false);
        selection.recall_group(4);
        assert_eq!(selection.chosen, [B].into());
        selection.recall_group(3);
        assert_eq!(selection.chosen, [A].into());
    }

    #[test]
    fn describes_a_battalion() {
        let sim = crate::first_match();
        let text = description(&sim, &sim.battalions()[0]);
        assert_eq!(text, "Bridgeward  15/15  100% morale  Defend");
    }

    #[test]
    fn finds_the_ground_under_the_pointer() {
        let map = Map::river_valley(0);
        for (x, y) in [(20.0, 30.0), (96.0, 96.0), (150.0, 120.0)] {
            let target = Vec3::new(x, drawn_height(&map, x, y).max(0.0), -y);
            let eye = target + Vec3::new(20.0, 45.0, 30.0);
            let ray = Ray3d::new(eye, Dir3::new(target - eye).unwrap());
            let hit = ground_under(&map, ray).unwrap();
            assert!(hit.distance(Vec2::new(x, y)) < 0.1, "{hit} for {x}, {y}");
        }
        let sky = Ray3d::new(Vec3::Y * 50.0, Dir3::Y);
        assert_eq!(ground_under(&map, sky), None);
    }
}
