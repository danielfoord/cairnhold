//! Choosing battalions and sending them places.

use std::collections::BTreeSet;

use bevy::{
    camera::visibility::NoFrustumCulling, light::NotShadowCaster, prelude::*, window::PrimaryWindow,
};
use cairnhold_sim::{
    Battalion, BattalionId, BuildingId, Command, Destination, Map, PlayerId, Rally, Sim, Stance,
};

use crate::{
    Match,
    builder::Builder,
    buildings::placing,
    hud::Interface,
    loading::{MakeWorld, loaded},
    matches::SetUp,
    menu::{Menu, closed},
    replay::watching,
    soldiers::Drawn,
    terrain::{drawn_height, point},
    training::building_under,
    walls::standing_height,
};

/// The player at this computer.
pub const PLAYER: PlayerId = PlayerId(0);

/// Pixels the pointer must move before a click becomes a drag.
const DRAG: f32 = 6.0;
/// Pixels from a soldier within which a click still counts.
const REACH: f32 = 34.0;
/// Seconds that the mark on the ground stays after an order.
const MARK_TIME: f32 = 0.7;
/// How many times as large as a soldier's ring it is at first.
const MARK_SIZE: f32 = 3.4;

pub struct SelectionPlugin {
    /// Start with all of the player's battalions selected.
    pub all: bool,
    /// Start with the first building, or all battalions, of this kind selected.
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

#[derive(Component)]
struct OrderMark {
    /// Metres east and north.
    at: Vec2,
    left: Timer,
}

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
            // Builders aren't part of the army.
            let own = own.filter(|b| !b.is_builder());
            selection.chosen = own.map(|b| b.id()).collect();
        }
        if let Some(kind) = &self.building {
            let sim = &app.world().resource::<Match>().0;
            let mut own = sim.buildings().iter().filter(|b| b.owner() == PLAYER);
            selection.building = own.find(|b| b.kind() == kind).map(|b| b.id());
            if let Some(stats) = sim.data().battalions.get(kind) {
                let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
                let own = own.filter(|b| b.stats().name == stats.name);
                selection.chosen = own.map(|b| b.id()).collect();
            }
        }
        app.insert_resource(selection)
            .init_resource::<Presses>()
            .add_systems(Startup, make_look)
            .add_systems(SetUp, forget)
            .add_systems(MakeWorld, add_box)
            .add_systems(
                Update,
                (
                    (clear, select, use_groups, find_idle, order, set_stance)
                        .chain()
                        .run_if(
                            resource_exists::<Menu>
                                .and_then(loaded)
                                .and_then(closed)
                                .and_then(not(watching))
                                .and_then(not(placing)),
                        ),
                    show_box,
                    add_rings,
                    show_rings,
                    fade_marks,
                )
                    .chain(),
            );
    }
}

impl Selection {
    pub fn is_empty(&self) -> bool {
        self.chosen.is_empty() && self.building.is_none()
    }

    #[cfg(test)]
    pub fn of(battalions: impl IntoIterator<Item = BattalionId>) -> Self {
        Self {
            chosen: battalions.into_iter().collect(),
            ..default()
        }
    }

    #[cfg(test)]
    pub fn of_building(building: BuildingId) -> Self {
        Self {
            building: Some(building),
            ..default()
        }
    }

    pub fn battalions(&self) -> &BTreeSet<BattalionId> {
        &self.chosen
    }

    pub fn building(&self) -> Option<BuildingId> {
        self.building
    }

    /// The selected battalions, if all of them are builders.
    pub fn builders(&self, sim: &Sim) -> Vec<BattalionId> {
        let there = self.chosen.iter().filter_map(|&id| sim.battalion(id));
        if there.clone().all(Battalion::is_builder) {
            there.map(Battalion::id).collect()
        } else {
            Vec::new()
        }
    }

    /// Selects the player's next builder with nothing to do.
    pub fn next_idle(&mut self, sim: &Sim) {
        let now = self.chosen.first().copied();
        let idle = || idle_builders(sim).map(Battalion::id);
        let next = idle().find(|&id| Some(id) > now).or_else(|| idle().next());
        if let Some(next) = next {
            self.building = None;
            self.chosen = [next].into();
        }
    }

    /// Replaces the selection. When adding, picks what isn't chosen yet; if all of
    /// it is, takes it out instead.
    pub fn pick(&mut self, picked: BTreeSet<BattalionId>, adding: bool) {
        if !adding {
            self.chosen = picked;
        } else if picked.is_subset(&self.chosen) {
            self.chosen.retain(|id| !picked.contains(id));
        } else {
            self.chosen.extend(picked);
        }
    }

    /// The command that sends the selection somewhere. From a building, that is where
    /// new battalions go.
    pub fn go(&self, to: Destination, fighting: bool) -> Option<Command> {
        if let Some(building) = self.building {
            let rally = Rally::To(to.at);
            return Some(Command::SetRally { building, rally });
        }
        let battalions: Vec<_> = self.chosen.iter().copied().collect();
        match (battalions.is_empty(), fighting) {
            (true, _) => None,
            (_, true) => Some(Command::AttackMove { battalions, to }),
            (_, false) => Some(Command::Move { battalions, to }),
        }
    }

    /// Selects only this battalion.
    pub fn only(&mut self, battalion: BattalionId) {
        self.building = None;
        self.chosen = [battalion].into();
    }

    /// The saved groups with their numbers, as they are on the keyboard.
    pub fn groups(&self) -> impl Iterator<Item = (usize, &BTreeSet<BattalionId>)> {
        let numbers = (1..10).chain([0]);
        numbers
            .map(|number| (number, &self.groups[number]))
            .filter(|(_, group)| !group.is_empty())
    }

    pub fn save_group(&mut self, number: usize) {
        self.groups[number] = self.chosen.clone();
    }

    /// Selects a group. An empty group changes nothing.
    pub fn recall_group(&mut self, number: usize) {
        if !self.groups[number].is_empty() {
            self.building = None;
            self.chosen = self.groups[number].clone();
        }
    }
}

/// The player's builders with nothing to do.
pub fn idle_builders(sim: &Sim) -> impl Iterator<Item = &Battalion> {
    let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
    own.filter(|b| b.is_idle_builder())
}

fn find_idle(
    keys: Res<ButtonInput<KeyCode>>,
    current: Res<Match>,
    mut selection: ResMut<Selection>,
) {
    if keys.just_pressed(KeyCode::KeyB) {
        selection.next_idle(&current.0);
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

/// The enemy battalion under the pointer.
pub fn enemy_at(
    pointer: Vec2,
    sim: &Sim,
    camera: &Camera,
    eye: &GlobalTransform,
    drawn: &Query<(&Drawn, &GlobalTransform)>,
) -> Option<BattalionId> {
    let enemies = drawn.iter().filter_map(|(drawn, transform)| {
        let owner = sim.battalion(drawn.battalion)?.owner();
        let chest = transform.translation() + Vec3::Y;
        let at = camera.world_to_viewport(eye, chest).ok()?;
        (owner != PLAYER).then_some((drawn.battalion, at))
    });
    at_click(pointer, enemies)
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

fn clear(
    keys: Res<ButtonInput<KeyCode>>,
    mut presses: ResMut<Presses>,
    mut selection: ResMut<Selection>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        selection.chosen.clear();
        selection.building = None;
        presses.select = None;
    }
}

fn select(
    interface: Interface,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    drawn: Query<(&Drawn, &GlobalTransform)>,
    current: Res<Match>,
    mut presses: ResMut<Presses>,
    mut selection: ResMut<Selection>,
) {
    let Some(pointer) = window.cursor_position() else {
        return;
    };
    // A drag may end on the interface, but not start there.
    if buttons.just_pressed(MouseButton::Left) && !interface.is_under_pointer() {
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
    interface: Interface,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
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
    if buttons.just_pressed(MouseButton::Right) && !interface.is_under_pointer() {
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
    if start.distance(pointer) < DRAG
        && let Some(target) = enemy_at(pointer, &current.0, camera, eye, &drawn)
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
    // Builders finish and repair the player's own.
    let builders = selection.builders(&current.0);
    let own = camera.viewport_to_world(eye, pointer).ok();
    let own = own.and_then(|ray| building_under(&current.0, ray, true));
    if start.distance(pointer) < DRAG
        && let Some(building) = own
        && builders.iter().any(|&id| current.0.can_work(id, building))
    {
        current
            .0
            .order(PLAYER, Command::Work { builders, building });
        return;
    }
    let ground = |at: Vec2| {
        let ray = camera.viewport_to_world(eye, at).ok()?;
        ground_under(current.0.map(), ray)
    };
    // A click on one's own wall is for its top, not the ground behind it.
    let top = camera.viewport_to_world(eye, start).ok();
    let top = top.and_then(|ray| own_wall_under(&current.0, ray));
    let Some(at) = top.or_else(|| ground(start)) else {
        return;
    };
    let facing = if start.distance(pointer) < DRAG {
        None
    } else {
        ground(pointer).map(|towards| towards - at)
    };
    let to = Destination {
        at: point(at.x, at.y),
        facing: facing.map(|facing| point(facing.x, facing.y)),
    };
    let fighting = keys.any_pressed([KeyCode::AltLeft, KeyCode::AltRight]);
    if let Some(command) = selection.go(to, fighting) {
        current.0.order(PLAYER, command);
    }
    commands.spawn((
        Mesh3d(meshes.add(order_ring(current.0.map(), at, MARK_SIZE))),
        MeshMaterial3d(if fighting {
            look.attack.clone()
        } else {
            look.ordered.clone()
        }),
        NotShadowCaster,
        // Its shape changes, and Bevy would go by the first one.
        NoFrustumCulling,
        OrderMark {
            at,
            left: Timer::from_seconds(MARK_TIME, TimerMode::Once),
        },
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
    if keys.just_pressed(KeyCode::KeyV) {
        let battalions = selection.battalions().iter().copied().collect();
        current.0.order(PLAYER, Command::SwapWeapons { battalions });
    }
}

/// The middle of the piece of the player's wall that a line of sight meets.
fn own_wall_under(sim: &Sim, ray: Ray3d) -> Option<Vec2> {
    let wall = sim.building(building_under(sim, ray, true)?)?;
    let middle = wall.site().middle(wall.stats().size);
    let is_top = wall.stats().wall && wall.is_open();
    is_top.then(|| Vec2::new(middle.x.to_f32(), middle.y.to_f32()))
}

/// The mark of an order. It follows the ground, or a slope would cover part of it.
fn order_ring(map: &Map, middle: Vec2, size: f32) -> Mesh {
    ring(|out| {
        let at = middle + Vec2::new(out.x, -out.z) * size;
        // On the river it lies on the surface.
        let height = standing_height(map, at.x, at.y).max(0.0);
        Vec3::new(at.x, height + 0.15, -at.y)
    })
}

/// A ring about a metre across, with each point of it put somewhere by `place`.
fn ring(place: impl Fn(Vec3) -> Vec3) -> Mesh {
    const SIDES: u32 = 28;
    let mut ring = Builder::default();
    for i in 0..=SIDES {
        let angle = i as f32 / SIDES as f32 * std::f32::consts::TAU;
        let out = Vec3::new(angle.cos(), 0.0, angle.sin());
        for radius in [0.40, 0.49] {
            ring.vertex(place(out * radius), Vec3::Y, [0.0, 0.0], Vec3::ONE);
        }
    }
    for i in 0..SIDES {
        let a = i * 2;
        ring.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
    }
    ring.build()
}

fn make_look(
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
        ring: meshes.add(ring(|at| at)),
    });
}

fn forget(mut selection: ResMut<Selection>, mut presses: ResMut<Presses>) {
    *selection = Selection::default();
    *presses = Presses::default();
}

fn add_box(mut commands: Commands) {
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
    scale: Res<UiScale>,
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
    let area = Rect::from_corners(start / scale.0, pointer / scale.0);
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
    current: Res<Match>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut marks: Query<(Entity, &mut OrderMark, &Mesh3d)>,
) {
    for (entity, mut mark, mesh) in &mut marks {
        if mark.left.tick(time.delta()).is_finished() {
            commands.entity(entity).despawn();
        } else if let Some(mut mesh) = meshes.get_mut(&mesh.0) {
            let size = 0.4 + (MARK_SIZE - 0.4) * mark.left.fraction_remaining();
            *mesh = order_ring(current.0.map(), mark.at, size);
        }
    }
}

#[cfg(test)]
mod tests {
    use cairnhold_sim::Cell;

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
    fn goes_where_it_is_sent() {
        let to = Destination {
            at: point(3.0, 4.0),
            facing: None,
        };
        let mut selection = Selection::default();
        assert!(selection.go(to, false).is_none());
        selection.pick([A].into(), false);
        assert!(matches!(
            selection.go(to, false),
            Some(Command::Move { .. })
        ));
        assert!(matches!(
            selection.go(to, true),
            Some(Command::AttackMove { .. })
        ));
        selection.pick([].into(), false);
        selection.building = Some(BuildingId(7));
        assert!(matches!(
            selection.go(to, false),
            Some(Command::SetRally { .. })
        ));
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
    fn the_mark_of_an_order_is_never_under_the_ground() {
        let map = Map::river_valley(0);
        let mut steepest = 0.0_f32;
        for (x, y) in (2..95).flat_map(|x| (2..95).map(move |y| (x * 2, y * 2))) {
            let middle = Vec2::new(x as f32, y as f32);
            if !map.passable(Cell::containing(point(middle.x, middle.y))) {
                continue;
            }
            let mesh = order_ring(&map, middle, MARK_SIZE);
            let points = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap();
            let points = points.as_float3().unwrap();
            // Also halfway along the edges between the points.
            for i in 0..points.len() - 2 {
                let (a, b) = (Vec3::from(points[i]), Vec3::from(points[i + 2]));
                for at in [a, a.midpoint(b)] {
                    let ground = drawn_height(&map, at.x, -at.z).max(0.0);
                    assert!(at.y > ground + 0.02, "{at} under {ground}");
                }
                let from = drawn_height(&map, middle.x, middle.y).max(0.0);
                steepest = steepest.max(a.y - 0.15 - from);
            }
        }
        assert!(steepest > 0.3, "a flat ring would be covered: {steepest}");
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
