//! What is always around the match: money at the top, and at the bottom the map, what
//! is selected, and what it can do. The last two are in `minimap` and `training`.

use bevy::{
    ecs::system::SystemParam,
    picking::hover::Hovered,
    prelude::*,
    ui_widgets::{Activate, Button},
    window::PrimaryWindow,
};
use cairnhold_sim::{
    Battalion, BattalionId, Building, BuildingId, BuildingStats, Faction, Forecast, Fx, GameData,
    River, Sim, Study, TICKS_PER_SECOND,
};

use crate::{
    Match,
    buildings::GOLD,
    menu::{EDGE, FAINT, PANEL, TEXT, button_in, button_look, label},
    selection::{PLAYER, Selection},
    training::{Action, building_where, selected, status},
};

/// The smallest window that everything fits in.
pub const SMALLEST: Vec2 = Vec2::new(1280.0, 720.0);
/// Between panels, and between them and the window's edges.
pub const GAP: f32 = 10.0;
/// Width of the map's panel.
pub const LEFT: f32 = 206.0;
/// Width of the panel with what the selection can do.
pub const RIGHT: f32 = 276.0;
/// How many battalions have a card each.
const CARDS: usize = 15;
/// Up to this many battalions have cards with everything about them.
const LARGE_CARDS: usize = 3;

const HEALTH: Color = Color::srgb(0.36, 0.74, 0.42);
const MORALE: Color = Color::srgb(0.42, 0.62, 0.86);
const WARNING: Color = Color::srgb(1.0, 0.62, 0.30);
const EMPTY: Color = Color::srgba(0.0, 0.0, 0.0, 0.55);

/// A panel. Clicks on it aren't meant for the match behind it.
#[derive(Component, Default)]
#[require(Hovered)]
pub struct Solid;

/// Tells whether the pointer is on the interface.
#[derive(SystemParam)]
pub struct Interface<'w, 's> {
    parts: Query<'w, 's, &'static Hovered, Or<(With<Button>, With<Solid>)>>,
}

impl Interface<'_, '_> {
    pub fn is_under_pointer(&self) -> bool {
        self.parts.iter().any(|hovered| hovered.get())
    }
}

/// Tells about the button under the pointer. Otherwise it says this.
#[derive(Component)]
pub struct Tip(pub String);

/// A line with a `Tip`, as high as three so that the buttons above it stay in place.
pub fn tip_line(otherwise: &str) -> impl Bundle {
    (
        Tip(otherwise.into()),
        label("", 12.0, FAINT),
        Node {
            min_height: px(46),
            ..default()
        },
    )
}

/// What a `Tip` says about a button.
#[derive(Component)]
pub struct About(pub String);

pub struct HudPlugin;

#[derive(Component)]
struct Money;

#[derive(Component)]
struct Army;

/// What the river does next.
#[derive(Component)]
struct RiverLine;

/// The panel with what is selected.
#[derive(Component)]
struct Middle;

/// Selects a battalion.
#[derive(Component)]
struct Card(BattalionId);

/// A number that changes while a panel is shown.
#[derive(Component, Clone, Copy)]
enum Measure {
    Soldiers(BattalionId),
    Description(BattalionId),
    Health(BattalionId),
    Morale(BattalionId),
    Building(BuildingId),
}

/// What the middle shows. It is made again when this changes.
#[derive(Clone, Debug, PartialEq)]
enum Shown {
    Nothing,
    Battalions(Vec<BattalionId>),
    Building {
        id: BuildingId,
        study: Option<String>,
        queue: Vec<String>,
    },
}

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(pick_card)
            .add_systems(Startup, setup)
            .add_systems(
                Update,
                (
                    fit_window,
                    write_money,
                    write_river,
                    show_tips,
                    (show_middle, write_measures).chain(),
                ),
            );
    }
}

/// How a panel looks, and where it is.
pub fn panel(place: Node) -> impl Bundle {
    (
        Solid,
        Node {
            flex_direction: FlexDirection::Column,
            row_gap: px(5),
            padding: UiRect::all(px(9)),
            border: UiRect::all(px(1)),
            ..place
        },
        BackgroundColor(PANEL),
        BorderColor::all(EDGE),
        GlobalZIndex(20),
    )
}

fn setup(mut commands: Commands) {
    // Spans the window to keep a panel in its middle. Clicks go through it.
    let across = |node: Node| {
        (
            Node {
                position_type: PositionType::Absolute,
                justify_content: JustifyContent::Center,
                ..node
            },
            Pickable::IGNORE,
        )
    };
    commands
        .spawn(across(Node {
            top: px(GAP),
            left: px(LEFT),
            right: px(LEFT),
            ..default()
        }))
        .with_children(|row| {
            row.spawn(panel(Node::default())).with_children(|strip| {
                strip
                    .spawn(Node {
                        column_gap: px(26),
                        ..default()
                    })
                    .with_children(|line| {
                        line.spawn((Money, label("", 18.0, GOLD)));
                        line.spawn((Army, label("", 18.0, TEXT)));
                        line.spawn((RiverLine, label("", 18.0, TEXT)));
                    });
            });
        });
    commands
        .spawn(across(Node {
            bottom: px(GAP),
            left: px(LEFT + 2.0 * GAP),
            right: px(RIGHT + 2.0 * GAP),
            align_items: AlignItems::End,
            ..default()
        }))
        .with_children(|row| {
            row.spawn((Middle, panel(Node::default())));
        });
}

/// Larger in larger windows, but less so than the window.
fn scale(window: Vec2) -> f32 {
    (window / SMALLEST).min_element().clamp(1.0, 4.0).sqrt()
}

fn fit_window(window: Option<Single<&Window, With<PrimaryWindow>>>, mut ui: ResMut<UiScale>) {
    if let Some(window) = window {
        let wanted = scale(window.size());
        if ui.0 != wanted {
            ui.0 = wanted;
        }
    }
}

fn write(text: &mut Mut<Text>, now: String) {
    if text.0 != now {
        text.0 = now;
    }
}

fn write_money(
    current: Res<Match>,
    mut money: Single<&mut Text, (With<Money>, Without<Army>)>,
    mut army: Single<&mut Text, (With<Army>, Without<Money>)>,
) {
    write(&mut money, format!("Money {}", current.0.money(PLAYER)));
    let points = current.0.command_points(PLAYER);
    write(
        &mut army,
        format!("Army {}/{}", points.used, points.allowed),
    );
}

fn about_river(forecast: Forecast) -> String {
    let seconds = forecast.left.div_ceil(TICKS_PER_SECOND);
    let time = format!("{}:{:02}", seconds / 60, seconds % 60);
    match (forecast.now, forecast.next) {
        (River::Flood, _) => format!("Fords flooded for {time}"),
        (River::Ice, _) => format!("Ice breaks in {time}"),
        (_, River::Ice) => format!("River freezes in {time}"),
        _ => format!("Fords flood in {time}"),
    }
}

fn write_river(current: Res<Match>, line: Single<(&mut Text, &mut TextColor), With<RiverLine>>) {
    let (mut text, mut color) = line.into_inner();
    let forecast = current.0.river();
    let words = if current.0.floods() {
        about_river(forecast)
    } else {
        String::new()
    };
    write(&mut text, words);
    let is_near = forecast.nearness > Fx::ZERO;
    color.set_if_neq(TextColor(if is_near { WARNING } else { TEXT }));
}

fn show_tips(
    buttons: Query<(&Hovered, &About)>,
    interface: Interface,
    window: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    current: Res<Match>,
    mut tips: Query<(&Tip, &mut Text)>,
) {
    let about = buttons.iter().find(|(hovered, _)| hovered.get());
    let mut about = about.map(|(_, about)| about.0.clone());
    if about.is_none()
        && !interface.is_under_pointer()
        && let (Ok(window), Ok((camera, eye))) = (window.single(), camera.single())
        && let Some(pointer) = window.cursor_position()
        && let Ok(ray) = camera.viewport_to_world(eye, pointer)
    {
        about = about_place(&current.0, ray);
    }
    for (tip, mut text) in &mut tips {
        write(&mut text, about.as_ref().unwrap_or(&tip.0).clone());
    }
}

/// What an outpost or a lair along a line of sight is for.
fn about_place(sim: &Sim, ray: Ray3d) -> Option<String> {
    let neutral = |b: &Building| b.stats().faction == Faction::Neutral;
    let building = sim
        .view(PLAYER)
        .building(building_where(sim, ray, neutral)?)?;
    let stats = building.stats();
    Some(format!(
        "{}: {}",
        stats.name,
        about_building(sim.data(), stats)
    ))
}

/// What a building is for.
pub fn about_building(data: &GameData, stats: &BuildingStats) -> String {
    let mut uses = Vec::new();
    if let Some(income) = stats.income {
        let every = income.every.to_f32();
        uses.push(format!("Earns up to {} every {every} s", income.amount));
    }
    let names = |kinds: Vec<Option<&String>>| {
        let names: Vec<&str> = kinds.into_iter().flatten().map(|n| n.as_str()).collect();
        names.join(", ")
    };
    if !stats.trains.is_empty() {
        let all = stats.trains.iter().map(|kind| data.battalions.get(kind));
        let all = names(all.map(|stats| stats.map(|s| &s.name)).collect());
        uses.push(format!("Trains {all}"));
    }
    if !stats.researches.is_empty() {
        let all = stats.researches.iter().map(|kind| data.upgrades.get(kind));
        let all = names(all.map(|stats| stats.map(|s| &s.name)).collect());
        uses.push(format!("Researches {all}"));
    }
    if stats.command_points > 0 {
        uses.push(format!("Army limit +{}", stats.command_points));
    }
    if let Some(outpost) = stats.outpost {
        let seconds = outpost.seconds.to_f32();
        uses.push(format!(
            "Hold the ground around it for {seconds} s to take it"
        ));
    }
    if let Some(lair) = &stats.lair {
        let worth = lair.chests * lair.worth;
        uses.push(format!(
            "Destroy it, then pick up its chests, worth {worth} in all"
        ));
    }
    if stats.wall {
        uses.push("Nobody gets through it. Drag to place it. This is the price of 2 m".into());
    }
    if stats.stairs {
        uses.push("Leads onto a wall, where soldiers shoot farther and are hurt less".into());
    }
    if stats.gate {
        uses.push("Opens for your soldiers only. Place it in a wall".into());
    }
    if let Some(leads) = stats.leads {
        let range = leads.range.to_f32();
        uses.push(format!("Battalions within {range} m fight better"));
    }
    if stats.haven {
        uses.push("Battalions get new soldiers near it".into());
    }
    uses.join(". ")
}

/// What a building is working on.
pub fn study_name(sim: &Sim, study: &Study) -> String {
    let stats = study.upgrade.as_ref().map(|u| sim.data().upgrades.get(u));
    match stats {
        Some(stats) => stats.map_or(String::new(), |stats| stats.name.clone()),
        None => "Next level".into(),
    }
}

fn look(sim: &Sim, selection: &Selection) -> Shown {
    if let Some(building) = selected(sim, selection) {
        return Shown::Building {
            id: building.id(),
            study: building.study().map(|study| study_name(sim, study)),
            queue: building.queue().iter().map(|t| t.kind.clone()).collect(),
        };
    }
    let all = selection.battalions().iter().copied();
    let alive: Vec<_> = all.filter(|&id| sim.battalion(id).is_some()).collect();
    if alive.is_empty() {
        Shown::Nothing
    } else {
        Shown::Battalions(alive)
    }
}

fn show_middle(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    middle: Single<Entity, With<Middle>>,
    mut shown: Local<Option<Shown>>,
) {
    let sim = &current.0;
    let next = look(sim, &selection);
    if shown.as_ref() == Some(&next) {
        return;
    }
    let mut middle = commands.entity(*middle);
    middle.despawn_children();
    middle.with_children(|panel| match &next {
        Shown::Nothing => {
            for line in [
                "Click a battalion or a building to select it. Drag a box for several.",
                "W A S D or the window's edges move the view, Q and E turn it, the wheel zooms.",
            ] {
                panel.spawn(label(line, 13.0, FAINT));
            }
        }
        Shown::Battalions(all) => show_cards(panel, sim, all),
        Shown::Building { id, study, queue } => {
            let name = sim.building(*id).map_or("", |b| &b.stats().name);
            panel.spawn(label(name, 18.0, TEXT));
            bar(panel, Measure::Building(*id), HEALTH, px(320));
            panel.spawn((Measure::Building(*id), label("", 14.0, GOLD)));
            let study = study.iter().map(|name| (Action::StopResearch(*id), name));
            let queue = queue.iter().enumerate().filter_map(|(place, kind)| {
                let stats = sim.data().battalions.get(kind)?;
                Some((Action::Cancel(*id, place), &stats.name))
            });
            let waiting: Vec<_> = study.chain(queue).collect();
            if waiting.is_empty() {
                return;
            }
            panel.spawn(label("Click to cancel:", 12.0, FAINT));
            let row = Node {
                justify_content: JustifyContent::Start,
                max_width: px(420),
                ..wrapped()
            };
            panel.spawn(row).with_children(|row| {
                for (action, name) in waiting {
                    row.spawn((
                        action,
                        button_look(Val::Auto, JustifyContent::Center),
                        children![label(name, 13.0, TEXT)],
                    ));
                }
            });
        }
    });
    *shown = Some(next);
}

fn wrapped() -> Node {
    Node {
        flex_wrap: FlexWrap::Wrap,
        justify_content: JustifyContent::Center,
        column_gap: px(6),
        row_gap: px(6),
        ..default()
    }
}

fn show_cards(panel: &mut ChildSpawnerCommands, sim: &Sim, all: &[BattalionId]) {
    let large = all.len() <= LARGE_CARDS;
    // The last place tells how many don't fit.
    let shown = if all.len() > CARDS {
        CARDS - 1
    } else {
        all.len()
    };
    panel.spawn(wrapped()).with_children(|row| {
        for &id in &all[..shown] {
            let name = sim.battalion(id).map_or("", |b| &b.stats().name);
            let node = Node {
                width: px(if large { 250 } else { 144 }),
                flex_direction: FlexDirection::Column,
                row_gap: px(4),
                padding: UiRect::all(px(6)),
                ..default()
            };
            let about = "Click to select only these. With Shift, leaves them out.";
            row.spawn((Card(id), About(about.into()), button_in(node)))
                .with_children(|card| {
                    card.spawn(Node {
                        justify_content: JustifyContent::SpaceBetween,
                        ..default()
                    })
                    .with_children(|line| {
                        line.spawn(label(name, 13.0, TEXT));
                        line.spawn((Measure::Soldiers(id), label("", 13.0, FAINT)));
                    });
                    bar(card, Measure::Health(id), HEALTH, percent(100));
                    let is_hero = sim.battalion(id).is_some_and(|b| b.is_hero());
                    if is_hero || sim.house_rules().morale {
                        bar(card, Measure::Morale(id), MORALE, percent(100));
                    }
                    if large {
                        card.spawn((Measure::Description(id), label("", 12.0, FAINT)));
                    }
                });
        }
    });
    if shown < all.len() {
        let more = format!("and {} more", all.len() - shown);
        panel.spawn(label(&more, 12.0, FAINT));
    }
}

/// A bar that is as full as what it measures.
fn bar(parent: &mut ChildSpawnerCommands, measure: Measure, color: Color, width: Val) {
    parent
        .spawn((
            Node {
                width,
                height: px(5),
                ..default()
            },
            BackgroundColor(EMPTY),
        ))
        .with_child((
            measure,
            Node {
                height: percent(100),
                ..default()
            },
            BackgroundColor(color),
        ));
}

fn health(battalion: &Battalion) -> f32 {
    let stats = battalion.stats();
    let left: f32 = battalion.soldiers().iter().map(|s| s.health.to_f32()).sum();
    left / (stats.health.to_f32() * stats.soldiers as f32)
}

impl Measure {
    /// How full a bar is, from 0 to 1.
    fn share(self, sim: &Sim) -> Option<f32> {
        let share = match self {
            Self::Health(id) => health(sim.battalion(id)?),
            Self::Morale(id) => {
                let battalion = sim.battalion(id)?;
                // Heroes don't run. Theirs shows what they have learned.
                if let Some(learned) = battalion.learned() {
                    return Some(learned.to_f32());
                }
                battalion.morale().to_f32() / battalion.full_morale().to_f32()
            }
            Self::Building(id) => {
                let building = sim.building(id)?;
                building.health().to_f32() / building.full_health().to_f32()
            }
            Self::Soldiers(_) | Self::Description(_) => return None,
        };
        Some(share.clamp(0.0, 1.0))
    }

    fn words(self, sim: &Sim) -> Option<String> {
        match self {
            Self::Soldiers(id) => {
                let battalion = sim.battalion(id)?;
                if let Some(level) = battalion.level() {
                    return Some(format!("level {level}"));
                }
                let (left, full) = (battalion.soldiers().len(), battalion.stats().soldiers);
                Some(format!("{left}/{full}"))
            }
            Self::Description(id) => Some(description(sim, sim.battalion(id)?)),
            Self::Building(id) => Some(status(sim, sim.building(id)?)),
            Self::Health(_) | Self::Morale(_) => None,
        }
    }
}

/// How a battalion is, and what it has.
fn description(sim: &Sim, battalion: &Battalion) -> String {
    if battalion.is_builder() {
        let Some(building) = battalion.works_on().and_then(|id| sim.building(id)) else {
            return if battalion.is_idle_builder() {
                "Nothing to do".into()
            } else {
                "On the way".into()
            };
        };
        let does = if building.is_finished() {
            "Repairs"
        } else {
            "Builds"
        };
        return format!("{does} {}", building.stats().name);
    }
    let mood = if battalion.is_routed() {
        "Routed".into()
    } else {
        format!("{:?}", battalion.stance())
    };
    let mut parts = vec![mood];
    if battalion.led().is_some() {
        parts.push("led".into());
    }
    if battalion.swarming().is_some() {
        parts.push("swarming".into());
    }
    if battalion.fed() > 0 {
        parts.push(format!("damage +{}%", battalion.fed()));
    }
    if let Some(left) = battalion.fades_in() {
        parts.push(format!("gone in {:.0} s", left.to_f32()));
    }
    parts.extend(battalion.abilities().map(|ability| ability.name.clone()));
    if battalion.rank() > 0 && !battalion.is_hero() {
        parts.push(format!("rank {}", battalion.rank() + 1));
    }
    let name = |upgrade: &str| {
        let stats = sim.data().upgrades.get(upgrade);
        stats.map_or(String::new(), |stats| stats.name.clone())
    };
    parts.extend(battalion.upgrades().map(name));
    parts.extend(battalion.awaited().map(|upgrade| name(upgrade) + "..."));
    parts.join(", ")
}

fn write_measures(
    current: Res<Match>,
    mut texts: Query<(&Measure, &mut Text)>,
    mut bars: Query<(&Measure, &mut Node), Without<Text>>,
) {
    for (measure, mut text) in &mut texts {
        if let Some(words) = measure.words(&current.0) {
            write(&mut text, words);
        }
    }
    for (measure, mut node) in &mut bars {
        if let Some(share) = measure.share(&current.0) {
            let width = percent(share * 100.0);
            if node.width != width {
                node.width = width;
            }
        }
    }
}

fn pick_card(
    click: On<Activate>,
    cards: Query<&Card>,
    keys: Option<Res<ButtonInput<KeyCode>>>,
    mut selection: ResMut<Selection>,
) {
    if let Ok(&Card(id)) = cards.get(click.entity) {
        let shift = [KeyCode::ShiftLeft, KeyCode::ShiftRight];
        let adding = keys.is_some_and(|keys| keys.any_pressed(shift));
        // With Shift this takes it out, as it is chosen already.
        selection.pick([id].into(), adding);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describes_a_battalion() {
        let mut sim = crate::first_match();
        let id = sim.battalions()[0].id();
        let text = |sim: &Sim| description(sim, sim.battalion(id).unwrap());
        assert_eq!(text(&sim), "Defend");
        sim.fit_out(id);
        assert_eq!(text(&sim), "Defend, Ford Plate, River Steel");
        for measure in [Measure::Health(id), Measure::Morale(id)] {
            assert_eq!(measure.share(&sim), Some(1.0));
        }
        assert_eq!(Measure::Soldiers(id).words(&sim).unwrap(), "15/15");
    }

    #[test]
    fn says_who_is_in_a_swarm() {
        for (count, text) in [(4, "Defend"), (5, "Defend, swarming")] {
            let mut sim = Sim::new(0);
            let stats = sim.data().battalions["mossbound"].clone();
            let (at, facing) = (
                sim.map().size() * Fx::ratio(1, 4),
                cairnhold_sim::Vec2::from_ints(0, 1),
            );
            let at = sim.map().nearest_open_point(at);
            for _ in 0..count {
                sim.spawn(PLAYER, &stats, at, facing);
            }
            for _ in 0..TICKS_PER_SECOND {
                sim.step();
            }
            assert_eq!(description(&sim, &sim.battalions()[0]), text);
        }
    }

    #[test]
    fn says_what_every_building_is_for() {
        let data = GameData::builtin().unwrap();
        let about = |kind: &str| about_building(&data, &data.buildings[kind]);
        assert!(about("millstead").starts_with("Earns up to 25 every 6 s"));
        assert!(about("muster_hall").contains("Trains Bridgeward"));
        assert!(about("hammer_mill").contains("River Steel"));
        for (kind, stats) in &data.buildings {
            assert!(!about_building(&data, stats).is_empty(), "{kind}");
        }
    }

    #[test]
    fn grows_with_the_window_but_never_shrinks() {
        assert_eq!(scale(SMALLEST), 1.0);
        assert_eq!(scale(SMALLEST / 2.0), 1.0);
        let large = scale(SMALLEST * 2.0);
        assert!(large > 1.3 && large < 2.0, "{large}");
        // A wide window has no more height for the panels.
        assert_eq!(scale(Vec2::new(3840.0, 720.0)), 1.0);
    }

    #[test]
    fn a_card_selects_only_its_battalion() {
        let sim = crate::first_match();
        let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
        let own: Vec<_> = own.map(|b| b.id()).collect();
        let mut app = App::new();
        app.insert_resource(Selection::of(own.clone()))
            .insert_resource(Match(sim))
            .init_resource::<UiScale>()
            .add_plugins(HudPlugin);
        app.update();
        let world = app.world_mut();
        let mut cards = world.query::<(Entity, &Card)>();
        assert_eq!(cards.iter(world).count(), own.len());
        let found = cards.iter(world).find(|(_, card)| card.0 == own[1]);
        let entity = found.unwrap().0;
        world.trigger(Activate { entity });
        assert_eq!(*world.resource::<Selection>().battalions(), [own[1]].into());
        app.update();
        let world = app.world_mut();
        assert_eq!(cards.iter(world).count(), 1);
    }

    #[test]
    fn the_river_is_told_in_minutes_and_seconds() {
        let forecast = |now, next, left| {
            about_river(Forecast {
                now,
                next,
                left,
                nearness: Fx::ZERO,
            })
        };
        let text = forecast(River::Calm, River::Flood, 3_600);
        assert_eq!(text, "Fords flood in 3:00");
        let text = forecast(River::Flood, River::Calm, 101);
        assert_eq!(text, "Fords flooded for 0:06");
        let text = forecast(River::Calm, River::Ice, 1_220);
        assert_eq!(text, "River freezes in 1:01");
        let text = forecast(River::Ice, River::Calm, 1);
        assert_eq!(text, "Ice breaks in 0:01");
    }
}
