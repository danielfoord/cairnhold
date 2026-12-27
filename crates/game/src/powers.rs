//! Lets the player choose and use their side's powers, and marks where powers work.

use bevy::{
    light::NotShadowCaster,
    picking::hover::Hovered,
    prelude::*,
    ui_widgets::{Activate, Button},
    window::PrimaryWindow,
};
use cairnhold_sim::{
    CELL_SIZE, CannotUse, Command, DamageType, Fx, Map, Power, PowerEffect, Sim, TICKS_PER_SECOND,
    Zone,
};

use crate::{
    Match,
    builder::Builder,
    buildings::{GOLD, Placing},
    hud::{About, Interface, Solid, Tip},
    keys::{Deed, Keys, Wanted},
    loading::{MakeWorld, loaded},
    look::{
        BOLD, FAINT, HEADING, Picture, Skin, TEXT, TITLE, WORK, button_of, cover, diamond, gauge,
        label, label_in, picture_button, rim,
    },
    matches::{PerMatch, SetUp},
    menu::Menu,
    orders::{Order, Price, State},
    replay::watching,
    selection::{PLAYER, Selection, enemy_at, ground_under},
    soldiers::Drawn,
    terrain::{drawn_height, point},
    training,
};

const OWN: Vec3 = Vec3::new(0.25, 0.85, 0.75);
const DANGER: Vec3 = Vec3::new(1.0, 0.16, 0.08);
const REFUSED: Vec3 = Vec3::new(0.45, 0.10, 0.08);
/// Metres that arrows of a strike fall in a second.
const FALL: f32 = 55.0;
/// Seconds before a strike lands at which they come into view.
const IN_VIEW: f32 = 0.7;

pub struct PowersPlugin;

/// What the next click is for.
#[derive(Resource, Default)]
pub struct Aiming(pub Option<Aim>);

#[derive(Clone, Debug, PartialEq)]
pub enum Aim {
    Power(String),
    /// A volley of poison from the selected archers.
    Poison,
}

#[derive(Resource, Default)]
struct Open(bool);

/// The power that the panel tells about.
#[derive(Resource, Default)]
struct Picked(Option<String>);

/// Opens and closes the panel.
#[derive(Component)]
pub struct Toggle;

/// What opens the panel, always at the right. The panel has a button that closes it.
#[derive(Component)]
struct Bar;

#[derive(Component)]
struct Points;

/// How much of the next point is earned.
#[derive(Component)]
struct NextPoint;

#[derive(Component)]
struct Panel;

/// The powers that the player has and can use, at hand while the panel is closed.
#[derive(Component)]
struct AtHand;

/// A power. A click uses it if it is ready, and tells about it if not.
#[derive(Component)]
pub struct PowerButton(pub String);

/// Chooses or uses the power that the panel tells about.
#[derive(Component)]
pub struct Act(pub String);

/// A mark on the ground. They are made again for each frame.
#[derive(Component)]
struct Mark;

#[derive(Resource)]
struct MarkPaint(Handle<StandardMaterial>);

impl Plugin for PowersPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Aiming>()
            .init_resource::<Open>()
            .init_resource::<Picked>()
            .add_observer(press)
            .add_systems(Startup, make_paint)
            .add_systems(SetUp, forget)
            .add_systems(MakeWorld, setup.run_if(not(watching)))
            .add_systems(
                Update,
                (
                    toggle_by_key,
                    (pick, show_panel).chain(),
                    show_at_hand,
                    (write_bar, quiet_bar),
                )
                    .run_if(resource_exists::<Menu>.and_then(not(watching))),
            )
            // After the selection has had its clicks, as for buildings.
            .add_systems(
                PostUpdate,
                (
                    clear_marks,
                    mark_zones,
                    mark_outposts,
                    (aim, aim_poison).run_if(
                        resource_exists::<Menu>
                            .and_then(loaded)
                            .and_then(not(watching)),
                    ),
                )
                    .chain()
                    .before(TransformSystems::Propagate),
            );
    }
}

fn make_paint(mut commands: Commands, mut materials: ResMut<Assets<StandardMaterial>>) {
    commands.insert_resource(MarkPaint(materials.add(StandardMaterial {
        unlit: true,
        ..default()
    })));
}

fn forget(mut aiming: ResMut<Aiming>, mut open: ResMut<Open>, mut picked: ResMut<Picked>) {
    aiming.0 = None;
    open.0 = false;
    picked.0 = None;
}

fn setup(mut commands: Commands, current: Res<Match>, menu: Option<Res<Menu>>) {
    if menu.is_none() || current.0.player(PLAYER).is_none() {
        return;
    }
    let place = |bottom: f32, height: f32| Node {
        position_type: PositionType::Absolute,
        right: px(10),
        bottom: px(bottom),
        width: px(212),
        height: px(height),
        align_items: AlignItems::Center,
        column_gap: px(10),
        ..default()
    };
    let above = GlobalZIndex(20);
    commands
        .spawn((
            (Toggle, Bar),
            about_bar(),
            Button,
            Hovered::default(),
            place(76.0, 34.0),
            above,
        ))
        .with_children(|bar| {
            bar.spawn(label_in(BOLD, "Powers", 17.0, TEXT));
            let line = Node {
                flex_grow: 1.0,
                height: px(9),
                ..default()
            };
            gauge(bar, NextPoint, WORK, line);
            let square = Node {
                width: px(24),
                height: px(24),
                margin: UiRect::right(px(5)),
                ..default()
            };
            let number = label_in(BOLD, "", 18.0, Color::WHITE);
            diamond(bar, square, Color::srgb(0.86, 0.52, 0.12), (Points, number));
        });
    let row = Node {
        column_gap: px(4),
        justify_content: JustifyContent::End,
        ..place(116.0, 32.0)
    };
    commands.spawn((AtHand, row, above, Pickable::IGNORE));
}

fn about_bar() -> About {
    About(Tip {
        key: Some(Deed::Powers),
        ..Tip::new("Powers", "What your side has earned by fighting.")
    })
}

/// The panel says more than the bar's tip, and is in its way.
fn quiet_bar(open: Res<Open>, bars: Query<Entity, With<Bar>>, mut commands: Commands) {
    if !open.is_changed() {
        return;
    }
    for bar in &bars {
        if open.0 {
            commands.entity(bar).remove::<About>();
        } else {
            commands.entity(bar).insert(about_bar());
        }
    }
}

/// What a power does.
fn about(power: &Power) -> String {
    let range = power.range.to_f32();
    let time = |seconds: Fx| seconds.to_f32();
    match &power.does {
        PowerEffect::Heal { percent } => {
            format!("Soldiers within {range} m get {percent}% of their health back.")
        }
        PowerEffect::Mend { health } => {
            let health = health.to_f32();
            format!("Buildings within {range} m get {health} health back.")
        }
        PowerEffect::Bless { seconds, .. } => format!(
            "Your battalions fight better within {range} m, for {} s.",
            time(*seconds)
        ),
        PowerEffect::Reveal { seconds } => format!(
            "Shows any place, {range} m around, for {} s.",
            time(*seconds)
        ),
        PowerEffect::Tithe { percent } => {
            format!("Pays {percent}% of the bounty on whatever falls to you.")
        }
        PowerEffect::Strike {
            warning, friends, ..
        } => {
            let whom = if *friends { "everyone" } else { "enemies" };
            let warning = time(*warning);
            format!("Harms {whom} within {range} m, {warning} s after you use it.")
        }
        PowerEffect::Summon { count, seconds, .. } => {
            format!("Brings {count} battalions for {} s.", time(*seconds))
        }
    }
}

fn toggle_by_key(wanted: Wanted, menu: Res<Menu>, mut open: ResMut<Open>) {
    if wanted.just(Deed::Powers) && !menu.is_open() {
        open.0 = !open.0;
    }
}

fn press(
    click: On<Activate>,
    toggles: Query<(), With<Toggle>>,
    powers: Query<&PowerButton>,
    acts: Query<&Act>,
    mut open: ResMut<Open>,
    mut picked: ResMut<Picked>,
    mut aiming: ResMut<Aiming>,
    mut placing: ResMut<Placing>,
    mut current: ResMut<Match>,
) {
    if toggles.contains(click.entity) {
        open.0 = !open.0;
    }
    if let Ok(PowerButton(power)) = powers.get(click.entity) {
        picked.0 = Some(power.clone());
    }
    let power = match (powers.get(click.entity), acts.get(click.entity)) {
        (Ok(PowerButton(power)), _) if is_ready(&current.0, power) => power,
        (_, Ok(Act(power))) => power,
        _ => return,
    };
    if !current.0.has_power(PLAYER, power) {
        let power = power.clone();
        current.0.order(PLAYER, Command::ChoosePower { power });
    } else if is_ready(&current.0, power) {
        placing.stop();
        aiming.0 = Some(Aim::Power(power.clone()));
        // Out of the way of the place to use it.
        open.0 = false;
    }
}

fn is_ready(sim: &Sim, power: &str) -> bool {
    let power_stats = sim.data().powers.get(power);
    power_stats.is_some_and(|power| power.reload > Fx::ZERO)
        && sim.has_power(PLAYER, power)
        && sim.power_ready_in(PLAYER, power) == Fx::ZERO
}

fn write_bar(
    current: Res<Match>,
    mut points: Single<&mut Text, With<Points>>,
    mut bar: Single<&mut Node, With<NextPoint>>,
) {
    points.set_if_neq(Text(current.0.points(PLAYER).to_string()));
    let width = percent(current.0.next_point(PLAYER).to_f32() * 100.0);
    if bar.width != width {
        bar.width = width;
    }
}

/// How a power stands with the player.
#[derive(Clone, Debug, PartialEq)]
enum Standing {
    Ready,
    /// Works all the time.
    Always,
    /// Seconds until it can be used again.
    Waits(u32),
    CanChoose,
    /// How many points it takes.
    TooFew(u32),
    /// Others have to be chosen first.
    Locked,
}

fn standing(sim: &Sim, power: &str) -> Standing {
    if sim.has_power(PLAYER, power) {
        let left = sim.power_ready_in(PLAYER, power).to_f32().ceil() as u32;
        return match left {
            0 if is_ready(sim, power) => Standing::Ready,
            0 => Standing::Always,
            left => Standing::Waits(left),
        };
    }
    match sim.can_choose(PLAYER, power) {
        Ok(()) => Standing::CanChoose,
        Err(CannotUse::TooFewPoints) => {
            let cost = sim.data().powers.get(power).map_or(0, |power| power.cost);
            Standing::TooFew(cost)
        }
        Err(_) => Standing::Locked,
    }
}

impl Standing {
    /// What it says on the power itself, and on the button beside what is told about it.
    fn words(&self, cost: u32) -> (String, String) {
        let time = |left: u32| format!("{}:{:02}", left / 60, left % 60);
        let (short, long) = match self {
            Self::Ready => ("Ready".into(), "Use it".into()),
            Self::Always => ("Always on".into(), "Always on".into()),
            Self::Waits(left) => (time(*left), format!("Ready in {}", time(*left))),
            Self::CanChoose => (
                format!("{cost} points"),
                format!("Choose it for {cost} points"),
            ),
            Self::TooFew(cost) => (format!("{cost} points"), format!("Needs {cost} points")),
            Self::Locked => ("Locked".into(), "Choose the ones above it first".into()),
        };
        (short, long)
    }

    fn can_act(&self) -> bool {
        matches!(self, Self::Ready | Self::CanChoose)
    }
}

/// The player's powers in rows, each below those that it needs.
fn tree(sim: &Sim) -> Vec<Vec<(&str, &Power)>> {
    let side = sim.player(PLAYER).map(|player| player.faction);
    let own = sim.data().powers.iter();
    let own = own.filter(|(_, power)| Some(power.faction) == side);
    let mut left: Vec<(&str, &Power)> = own.map(|(id, power)| (id.as_str(), power)).collect();
    left.sort_by_key(|(_, power)| (power.cost, &power.name));
    let mut rows: Vec<Vec<(&str, &Power)>> = Vec::new();
    while !left.is_empty() {
        let (row, rest): (Vec<_>, Vec<_>) = left.iter().copied().partition(|(_, power)| {
            let waits = |need: &String| left.iter().any(|(id, _)| id == need);
            !power.needs.iter().any(waits)
        });
        if row.is_empty() {
            // They need each other, so nobody can have them.
            break;
        }
        rows.push(row);
        left = rest;
    }
    rows
}

/// A power in the panel.
#[derive(Clone, Debug, PartialEq)]
struct Tile {
    id: String,
    standing: Standing,
    corner: Vec2,
    needs: Vec<String>,
}

/// How large a power is in the panel, and how far it is to the next.
const TILE: Vec2 = Vec2::new(206.0, 70.0);
const STEP: Vec2 = Vec2::new(218.0, 84.0);

fn tiles(sim: &Sim) -> Vec<Tile> {
    let mut tiles = Vec::new();
    for (row, powers) in tree(sim).into_iter().enumerate() {
        // Two fit side by side, and one goes in the middle.
        let first = STEP.x / 2.0 * (2.0 - powers.len() as f32);
        for (place, (id, power)) in powers.into_iter().enumerate() {
            tiles.push(Tile {
                id: id.into(),
                standing: standing(sim, id),
                corner: Vec2::new(first + STEP.x * place as f32, STEP.y * row as f32),
                needs: power.needs.clone(),
            });
        }
    }
    tiles
}

/// Tells about the power under the pointer.
fn pick(tiles: Query<(&Hovered, &PowerButton), With<Skin>>, mut picked: ResMut<Picked>) {
    let pointed = tiles.iter().find(|(hovered, _)| hovered.get());
    if let Some((_, PowerButton(power))) = pointed
        && picked.0.as_ref() != Some(power)
    {
        picked.0 = Some(power.clone());
    }
}

/// What the panel shows. It is made again when this changes.
type Shown = (Vec<Tile>, Option<String>, u32);

fn show_panel(
    mut commands: Commands,
    current: Res<Match>,
    open: Res<Open>,
    picked: Res<Picked>,
    panels: Query<Entity, With<Panel>>,
    mut shown: PerMatch<Option<Shown>>,
) {
    let shown = shown.get();
    let sim = &current.0;
    let next = open.0.then(|| {
        let tiles = tiles(sim);
        // First the one that the player is most likely to want.
        let first = tiles.iter().find(|tile| tile.standing.can_act());
        let first = first.or(tiles.first()).map(|tile| tile.id.clone());
        (tiles, picked.0.clone().or(first), sim.points(PLAYER))
    });
    if *shown == next {
        return;
    }
    // Tiles stay the same things while the panel is open, or a click that began on one
    // would end on another.
    for panel in &panels {
        commands.entity(panel).despawn();
    }
    if let Some((tiles, picked, points)) = &next {
        fill_panel(&mut commands, sim, tiles, picked.as_deref(), *points);
    }
    *shown = next;
}

fn fill_panel(
    commands: &mut Commands,
    sim: &Sim,
    tiles: &[Tile],
    picked: Option<&str>,
    points: u32,
) {
    let place = Node {
        position_type: PositionType::Absolute,
        top: px(54),
        left: percent(50),
        margin: UiRect::left(px(-480)),
        width: px(960),
        flex_direction: FlexDirection::Column,
        row_gap: px(12),
        padding: UiRect::axes(px(44), px(32)),
        ..default()
    };
    let height = tiles.iter().map(|tile| tile.corner.y + TILE.y);
    let height = height.fold(0.0, f32::max);
    commands
        .spawn((Panel, Solid, place, Skin::Slab, GlobalZIndex(21)))
        .with_children(|panel| {
            let line = Node {
                align_items: AlignItems::Center,
                column_gap: px(20),
                ..default()
            };
            panel.spawn(line).with_children(|line| {
                let title = Node {
                    flex_grow: 1.0,
                    ..default()
                };
                line.spawn(title)
                    .with_child(label_in(TITLE, "Powers", 38.0, HEADING));
                let left = match points {
                    1 => "1 point to spend".into(),
                    points => format!("{points} points to spend"),
                };
                line.spawn(label_in(BOLD, &left, 19.0, TEXT));
                line.spawn((
                    Toggle,
                    button_of(
                        Skin::Stone,
                        Node {
                            padding: UiRect::axes(px(20), px(6)),
                            ..default()
                        },
                    ),
                    children![label("Close", 19.0, TEXT)],
                ));
            });
            let sides = Node {
                column_gap: px(36),
                ..default()
            };
            panel.spawn(sides).with_children(|sides| {
                let left = Node {
                    width: px(STEP.x + TILE.x),
                    height: px(height),
                    flex_shrink: 0.0,
                    ..default()
                };
                sides.spawn(left).with_children(|left| {
                    add_lines(left, tiles);
                    for tile in tiles {
                        add_tile(left, sim, tile, picked == Some(&tile.id));
                    }
                });
                let tile = tiles.iter().find(|tile| picked == Some(&tile.id));
                if let Some(tile) = tile {
                    tell_about(sides, sim, tile);
                }
            });
        });
}

/// Lines from each power down to those that need it.
fn add_lines(parent: &mut ChildSpawnerCommands, tiles: &[Tile]) {
    const WIDE: f32 = 3.0;
    let mut line = |from: Vec2, to: Vec2| {
        let corner = from.min(to) - WIDE / 2.0;
        let size = (from - to).abs() + WIDE;
        let node = Node {
            position_type: PositionType::Absolute,
            left: px(corner.x),
            top: px(corner.y),
            width: px(size.x),
            height: px(size.y),
            ..default()
        };
        let gold = Color::srgb(0.85, 0.64, 0.25);
        parent.spawn((node, BackgroundColor(gold), Pickable::IGNORE));
    };
    for tile in tiles {
        for need in tiles.iter().filter(|other| tile.needs.contains(&other.id)) {
            let from = need.corner + Vec2::new(TILE.x / 2.0, TILE.y);
            let to = tile.corner + Vec2::new(TILE.x / 2.0, 0.0);
            let bend = to.y - (STEP.y - TILE.y) / 2.0;
            line(from, Vec2::new(from.x, bend));
            line(Vec2::new(from.x, bend), Vec2::new(to.x, bend));
            line(Vec2::new(to.x, bend), to);
        }
    }
}

fn add_tile(parent: &mut ChildSpawnerCommands, sim: &Sim, tile: &Tile, picked: bool) {
    let Some(power) = sim.data().powers.get(&tile.id) else {
        return;
    };
    let skin = if picked { Skin::Chosen } else { Skin::Stone };
    let node = Node {
        position_type: PositionType::Absolute,
        left: px(tile.corner.x),
        top: px(tile.corner.y),
        width: px(TILE.x),
        height: px(TILE.y),
        padding: UiRect::horizontal(px(10)),
        column_gap: px(10),
        align_items: AlignItems::Center,
        ..default()
    };
    let locked = tile.standing == Standing::Locked;
    parent
        .spawn((PowerButton(tile.id.clone()), button_of(skin, node)))
        .with_children(|button| {
            let picture = Node {
                width: px(48),
                height: px(48),
                flex_shrink: 0.0,
                ..default()
            };
            let icon = Picture::icon(&tile.id);
            let icon = if tile.standing.can_act() || tile.standing == Standing::Always {
                icon
            } else {
                icon.dimmed()
            };
            button.spawn(picture).with_children(|picture| {
                picture.spawn((cover(), icon));
                picture.spawn(rim());
            });
            let lines = Node {
                flex_direction: FlexDirection::Column,
                ..default()
            };
            button
                .spawn((lines, Pickable::IGNORE))
                .with_children(|lines| {
                    let color = if locked { FAINT } else { TEXT };
                    lines.spawn(label(&power.name, 17.0, color));
                    let (short, _) = tile.standing.words(power.cost);
                    let color = if tile.standing.can_act() { GOLD } else { FAINT };
                    lines.spawn(label_in(BOLD, &short, 15.0, color));
                });
        });
}

/// The right side of the panel.
fn tell_about(parent: &mut ChildSpawnerCommands, sim: &Sim, tile: &Tile) {
    let Some(power) = sim.data().powers.get(&tile.id) else {
        return;
    };
    let side = Node {
        flex_grow: 1.0,
        flex_basis: px(0),
        flex_direction: FlexDirection::Column,
        row_gap: px(12),
        ..default()
    };
    parent.spawn(side).with_children(|side| {
        let line = Node {
            align_items: AlignItems::Center,
            column_gap: px(16),
            ..default()
        };
        side.spawn(line).with_children(|line| {
            let picture = Node {
                width: px(92),
                height: px(92),
                flex_shrink: 0.0,
                ..default()
            };
            let edge = Outline::new(px(2), px(1), Color::srgb(0.78, 0.60, 0.29));
            line.spawn((picture, edge)).with_children(|picture| {
                picture.spawn((cover(), Picture::icon(&tile.id)));
                picture.spawn(rim());
            });
            let lines = Node {
                flex_direction: FlexDirection::Column,
                ..default()
            };
            line.spawn(lines).with_children(|lines| {
                lines.spawn(label_in(TITLE, &power.name, 30.0, HEADING));
                let cost = format!("{} points", power.cost);
                lines.spawn(label_in(BOLD, &cost, 17.0, GOLD));
            });
        });
        side.spawn(label(&about(power), 19.0, TEXT));
        side.spawn(label_in(BOLD, "Against it", 17.0, FAINT));
        side.spawn(label(&power.answer, 17.0, FAINT));
        let (_, words) = tile.standing.words(power.cost);
        let can_act = tile.standing.can_act();
        let skin = if can_act { Skin::Main } else { Skin::Stone };
        let node = Node {
            height: px(56),
            margin: UiRect::top(auto()),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        };
        let color = if can_act { TEXT } else { FAINT };
        side.spawn((
            Act(tile.id.clone()),
            button_of(skin, node),
            children![label_in(BOLD, &words, 20.0, color)],
        ));
    });
}

/// The powers that the player has and can use, as orders.
fn at_hand(sim: &Sim) -> Vec<(String, Order)> {
    let mut own = tree(sim).concat();
    own.retain(|(id, power)| sim.has_power(PLAYER, id) && power.reload > Fx::ZERO);
    let order = |(id, power): (&str, &Power)| {
        let state = match standing(sim, id) {
            Standing::Waits(left) => State::Waits {
                left,
                of: power.reload.to_f32().ceil() as u32,
            },
            _ => State::Ready,
        };
        let order = Order {
            does: None,
            icon: id.into(),
            name: power.name.clone(),
            about: about(power),
            price: Price::Free,
            key: None,
            state,
        };
        (id.to_string(), order)
    };
    own.into_iter().map(order).collect()
}

fn show_at_hand(
    mut commands: Commands,
    current: Res<Match>,
    row: Single<Entity, With<AtHand>>,
    buttons: Query<(Entity, &PowerButton), Without<Skin>>,
    mut shown: PerMatch<Vec<(String, Order)>>,
) {
    let shown = shown.get();
    let next = at_hand(&current.0);
    if *shown == next {
        return;
    }
    let same = shown
        .iter()
        .map(|(id, _)| id)
        .eq(next.iter().map(|(id, _)| id));
    if !same {
        commands
            .entity(*row)
            .despawn_children()
            .with_children(|row| {
                for (id, order) in &next {
                    let node = Node {
                        width: px(32),
                        height: px(32),
                        overflow: Overflow::clip(),
                        ..default()
                    };
                    row.spawn((
                        PowerButton(id.clone()),
                        training::about(order),
                        picture_button(node),
                    ))
                    .with_children(|button| training::draw(button, order, &Keys::default()));
                }
            });
    } else {
        // The buttons stay, so that a click isn't lost each second.
        for (entity, PowerButton(id)) in &buttons {
            if let Some((_, order)) = next.iter().find(|(other, _)| other == id) {
                commands
                    .entity(entity)
                    .insert(training::about(order))
                    .despawn_children()
                    .with_children(|button| training::draw(button, order, &Keys::default()));
            }
        }
    }
    *shown = next;
}

fn clear_marks(
    mut commands: Commands,
    marks: Query<(Entity, &Mesh3d), With<Mark>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for (mark, mesh) in &marks {
        meshes.remove(&mesh.0);
        commands.entity(mark).despawn();
    }
}

fn draw(commands: &mut Commands, meshes: &mut Assets<Mesh>, paint: &MarkPaint, shape: Builder) {
    commands.spawn((
        Mark,
        Mesh3d(meshes.add(shape.build())),
        MeshMaterial3d(paint.0.clone()),
        NotShadowCaster,
    ));
}

/// A line around a place, along the ground.
fn circle(f: &mut Builder, map: &Map, at: Vec2, range: f32, color: Vec3) {
    let steps = (range * 3.0).ceil().max(12.0) as usize;
    let on_ground = |step: usize| {
        let angle = step as f32 / steps as f32 * std::f32::consts::TAU;
        let at = at + Vec2::from_angle(angle) * range;
        Vec3::new(at.x, drawn_height(map, at.x, at.y) + 0.25, -at.y)
    };
    for step in 0..steps {
        f.limb(on_ground(step), on_ground(step + 1), [0.11, 0.11], color);
    }
}

/// Marks where powers work: the player's own, and every strike before it lands.
fn mark_zones(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    fixed: Res<Time<Fixed>>,
    current: Res<Match>,
) {
    let sim = &current.0;
    for zone in sim.zones() {
        if !zone.strikes && zone.owner != PLAYER {
            continue;
        }
        let mut f = Builder {
            coarse: true,
            ..default()
        };
        let at = Vec2::new(zone.at.x.to_f32(), zone.at.y.to_f32());
        let range = zone.range.to_f32();
        let color = if zone.strikes { DANGER } else { OWN };
        circle(&mut f, sim.map(), at, range, color);
        if zone.strikes {
            let now = sim.tick() as f32 + fixed.overstep_fraction();
            let left = (zone.until as f32 - now).max(0.0);
            // A second line closes in on the first until it lands.
            let part = 1.0 - left / (zone.until - zone.since).max(1) as f32;
            circle(&mut f, sim.map(), at, range * part.max(0.02), color);
            rain(&mut f, sim, zone, at, left / TICKS_PER_SECOND as f32);
        }
        draw(&mut commands, &mut meshes, &paint, f);
    }
}

/// Marks outposts that someone is taking, with a second line that shows how far.
fn mark_outposts(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    current: Res<Match>,
) {
    for building in current.view().buildings() {
        let stats = building.stats();
        let (Some(outpost), Some((by, part))) = (stats.outpost, building.taken_by()) else {
            continue;
        };
        let mut f = Builder {
            coarse: true,
            ..default()
        };
        let at = building.position();
        let at = Vec2::new(at.x.to_f32(), at.y.to_f32());
        let half = (stats.size.0 * CELL_SIZE) as f32 / 2.0;
        let range = half + outpost.range.to_f32();
        let color = if by == PLAYER { OWN } else { DANGER };
        circle(&mut f, current.0.map(), at, range, color);
        let inner = half + (range - half) * part.to_f32();
        circle(&mut f, current.0.map(), at, inner, color);
        draw(&mut commands, &mut meshes, &paint, f);
    }
}

/// Arrows on their way down, for a strike of arrows.
fn rain(f: &mut Builder, sim: &Sim, zone: &Zone, at: Vec2, left: f32) {
    let does = sim.data().powers.get(&zone.power).map(|power| &power.does);
    let falls = matches!(
        does,
        Some(PowerEffect::Strike {
            kind: DamageType::Arrow,
            ..
        })
    );
    if !falls || left > IN_VIEW {
        return;
    }
    let along = Vec3::new(0.25, -1.0, 0.1).normalize();
    for i in 0..170 {
        // Even over the circle: each a golden angle on from the last.
        let out = ((i as f32 + 0.5) / 170.0).sqrt() * zone.range.to_f32();
        let place = at + Vec2::from_angle(i as f32 * 2.399_963) * out;
        let ground = Vec3::new(place.x, drawn_height(sim.map(), place.x, place.y), -place.y);
        let late = (i * 37 % 100) as f32 / 100.0 * 0.12;
        let tip = ground - along * FALL * (left + late);
        let color = Vec3::new(0.16, 0.11, 0.07);
        f.limb(tip - along * 1.5, tip, [0.035, 0.035], color);
    }
}

/// Marks the enemy under the pointer, and has the selected archers shoot poison at them
/// on a click.
fn aim_poison(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    drawn: Query<(&Drawn, &GlobalTransform)>,
    (menu, selection): (Res<Menu>, Res<Selection>),
    interface: Interface,
    mut current: ResMut<Match>,
    mut aiming: ResMut<Aiming>,
) {
    if aiming.0 != Some(Aim::Poison) {
        return;
    }
    let gives_up = keys.just_pressed(KeyCode::Escape) || buttons.just_pressed(MouseButton::Right);
    if gives_up || selection.battalions().is_empty() {
        aiming.0 = None;
        return;
    }
    if menu.is_open() || interface.is_under_pointer() {
        return;
    }
    let Some(pointer) = window.cursor_position() else {
        return;
    };
    let (camera, eye) = *camera;
    let Some(target) = enemy_at(pointer, &current.0, camera, eye, &drawn) else {
        return;
    };
    if let Some(enemy) = current.0.battalion(target) {
        let at = Vec2::new(enemy.position().x.to_f32(), enemy.position().y.to_f32());
        let mut f = Builder {
            coarse: true,
            ..default()
        };
        circle(&mut f, current.0.map(), at, 6.0, REFUSED);
        draw(&mut commands, &mut meshes, &paint, f);
    }
    if buttons.just_pressed(MouseButton::Left) {
        let battalions = selection.battalions().iter().copied().collect();
        let order = Command::ShootPoison { battalions, target };
        current.0.order(PLAYER, order);
        aiming.0 = None;
    }
}

/// Shows where the power would work, and uses it on a click.
fn aim(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    menu: Res<Menu>,
    interface: Interface,
    mut current: ResMut<Match>,
    mut aiming: ResMut<Aiming>,
) {
    let Some(Aim::Power(power)) = aiming.0.clone() else {
        return;
    };
    if keys.just_pressed(KeyCode::Escape) || buttons.just_pressed(MouseButton::Right) {
        aiming.0 = None;
        return;
    }
    if menu.is_open() || interface.is_under_pointer() {
        return;
    }
    let pointer = window.cursor_position().unwrap_or(window.size() / 2.0);
    let (camera, eye) = *camera;
    let ray = camera.viewport_to_world(eye, pointer).ok();
    let Some(at) = ray.and_then(|ray| ground_under(current.0.map(), ray)) else {
        return;
    };
    let range = current.0.data().powers.get(&power);
    let range = range.map_or(0.0, |power| power.range.to_f32());
    let target = point(at.x, at.y);
    let can = current.0.can_use(PLAYER, &power, target).is_ok();
    let mut f = Builder {
        coarse: true,
        ..default()
    };
    let color = if can { OWN } else { REFUSED };
    circle(&mut f, current.0.map(), at, range, color);
    draw(&mut commands, &mut meshes, &paint, f);
    if can && buttons.just_pressed(MouseButton::Left) {
        let at = target;
        current.0.order(PLAYER, Command::UsePower { power, at });
        aiming.0 = None;
    }
}
