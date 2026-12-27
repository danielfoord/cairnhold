//! What is always around the match: the frame at the bottom with what is selected and what
//! it can do, the time at the top, money at the lower right, and what is said about the
//! thing under the pointer. The orders are in `training` and the small map in `minimap`.
//!
//! Sizes are for a window of 1440 by 810, which `fit_window` scales to the real one.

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
    buildings::{GOLD, IdleButton, Placing},
    camera::Goal,
    keys::{Deed, Keys},
    loading::{Awaited, MakeWorld},
    look::{
        self, BOLD, FAINT, HEADING, HEALTHY, HURT, LEARNED, Metal, Picture, Skin, TEXT, TITLE,
        WORK, cover, gauge, label, label_in, metal, picture_button, rim,
    },
    matches::PerMatch,
    menu::Page,
    pages,
    replay::watching,
    selection::{PLAYER, Selection, idle_builders},
    settings::Settings,
    training::{self, Action, building_where, key_mark, selected},
};

/// The smallest window that everything fits in.
pub const SMALLEST: Vec2 = Vec2::new(1280.0, 720.0);
/// The window that the sizes here are for.
const DESIGN: Vec2 = Vec2::new(1440.0, 810.0);
/// Up to this many battalions have large cards.
const LARGE_CARDS: usize = 5;
/// How many small ones there is room for.
const SMALL_CARDS: usize = 16;
/// How many battalions or studies in a building's queue have a small picture.
const QUEUE: usize = 7;
/// Room above the orders for groups, and between them.
const GROUPS: (f32, f32) = (288.0, 6.0);

const WARNING: Color = Color::srgb(1.0, 0.62, 0.30);

/// A part that takes clicks, which then aren't meant for the match behind it.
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

/// What is said about something.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tip {
    pub name: String,
    pub price: String,
    pub text: String,
    /// Why it can't be used, or how it is now.
    pub why: String,
    /// What it does, if there is a key for that too.
    pub key: Option<Deed>,
}

impl Tip {
    pub fn new(name: &str, text: &str) -> Self {
        Self {
            name: name.into(),
            text: text.into(),
            ..default()
        }
    }
}

/// What to say while the pointer is on a button.
#[derive(Component)]
pub struct About(pub Tip);

/// Where it is said.
#[derive(Component)]
pub struct TipBox;

#[derive(Component, Clone, Copy)]
enum TipPart {
    Name,
    Price,
    Text,
    Why,
}

pub struct HudPlugin;

#[derive(Component)]
struct Money;

#[derive(Component)]
struct Army;

#[derive(Component)]
struct Clock;

/// What the river does next.
#[derive(Component)]
struct RiverLine;

/// The parts of the frame that change with the selection.
#[derive(Component)]
struct Portrait;
#[derive(Component)]
pub struct Name;
#[derive(Component)]
pub struct Middle;

/// Saved groups, above the orders.
#[derive(Component)]
struct GroupRow;

#[derive(Component)]
struct GroupButton(usize);

/// The player's heroes, at the upper left.
#[derive(Component)]
struct HeroColumn;

/// Selects a hero, and shows where they are if they are selected already.
#[derive(Component)]
struct HeroButton(BattalionId);

/// Selects a battalion.
#[derive(Component)]
struct Card(BattalionId);

/// Something that changes while it is shown: a text, or how full a bar is.
#[derive(Component, Clone, Copy)]
pub enum Measure {
    Soldiers(BattalionId),
    Description(BattalionId),
    /// A bar, and a text with the numbers.
    Health(BattalionId),
    Learned(BattalionId),
    Morale(BattalionId),
    /// The health of a building, as a bar and a text.
    Building(BuildingId),
    Status(BuildingId),
    Progress(BuildingId, Work),
}

/// What a building works on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Work {
    Itself,
    Study,
    Training,
}

/// A bar that changes its colour when it is less than half full.
#[derive(Component)]
struct Wounds {
    hurt: bool,
}

/// What the frame shows. It is made again when this changes.
#[derive(Clone, Debug, PartialEq)]
struct Shown {
    icon: String,
    name: String,
    level: Option<usize>,
    middle: Content,
}

#[derive(Clone, Debug, PartialEq)]
enum Content {
    Nothing,
    Alone(BattalionId),
    Army(Vec<BattalionId>),
    /// The name of a kind of building.
    Placing(String),
    Building {
        id: BuildingId,
        finished: bool,
        /// Pictures and names of what it works on: the study, then the queue.
        study: Option<(String, String)>,
        queue: Vec<(String, String)>,
    },
}

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(pick_card)
            .add_observer(pick_group)
            .add_observer(pick_hero)
            .add_systems(MakeWorld, setup.run_if(not(watching)))
            .add_systems(Update, fit_window)
            .add_systems(
                Update,
                (
                    write_money,
                    write_clock,
                    write_river,
                    show_tip,
                    show_groups,
                    (show_heroes, show_selection, write_measures).chain(),
                )
                    .run_if(not(watching)),
            );
    }
}

/// The side whose look the interface has.
pub fn side(sim: &Sim) -> Faction {
    let player = sim.player(PLAYER);
    player.map_or(Faction::Valemark, |player| player.faction)
}

fn at(left: f32, top: f32, width: f32, height: f32) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(left),
        top: px(top),
        width: px(width),
        height: px(height),
        ..default()
    }
}

fn setup(
    mut commands: Commands,
    current: Res<Match>,
    assets: Option<Res<AssetServer>>,
    awaited: Option<ResMut<Awaited>>,
) {
    let sim = &current.0;
    if let (Some(assets), Some(mut awaited)) = (assets, awaited) {
        let icons = icons(sim.data());
        let names = icons.iter().map(String::as_str);
        look::keep_icons(names, &assets, &mut awaited, &mut commands);
    }
    let above = GlobalZIndex(20);
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                bottom: px(0),
                left: percent(50),
                margin: UiRect::left(px(-490)),
                width: px(980),
                height: px(200),
                ..default()
            },
            Pickable::IGNORE,
            above,
        ))
        .with_children(|frame| {
            frame.spawn((cover(), Picture::frame("core"), Pickable::IGNORE));
            // Clicks go through the picture where nothing is on it.
            for (left, top, width) in [
                (50.0, 104.0, 66.0),
                (116.0, 54.0, 124.0),
                (240.0, 82.0, 626.0),
                (866.0, 104.0, 66.0),
            ] {
                frame.spawn((Solid, at(left, top, width, 200.0 - top)));
            }
            frame.spawn((Portrait, at(127.0, 65.0, 102.0, 124.0), Pickable::IGNORE));
            frame.spawn((
                Name,
                at(252.0, 54.0, 320.0, 26.0),
                Pickable::IGNORE,
                children![label_in(TITLE, "", 21.0, HEADING)],
            ));
            let middle = Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(5),
                padding: UiRect::all(px(3)),
                ..at(252.0, 94.0, 312.0, 98.0)
            };
            frame.spawn((Middle, middle, Pickable::IGNORE));
            let groups = Node {
                column_gap: px(GROUPS.1),
                ..at(582.0, 44.0, GROUPS.0, 30.0)
            };
            frame.spawn((GroupRow, groups, Pickable::IGNORE));
            training::add_cells(frame);
            add_tip(frame);
        });
    let purse = Node {
        position_type: PositionType::Absolute,
        right: px(0),
        bottom: px(0),
        width: px(228),
        height: px(61),
        ..default()
    };
    commands
        .spawn((Solid, purse, above))
        .with_children(|purse| {
            purse.spawn((cover(), Picture::frame("purse"), Pickable::IGNORE));
            let place = |left: f32| Node {
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                column_gap: px(7),
                ..at(left, 20.0, 98.0, 33.0)
            };
            purse.spawn(place(12.0)).with_children(|line| {
                add_coin(line);
                line.spawn((Money, label_in(BOLD, "", 20.0, GOLD)));
            });
            purse
                .spawn(place(118.0))
                .with_child((Army, label_in(BOLD, "", 20.0, TEXT)));
        });
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: px(0),
                left: percent(50),
                margin: UiRect::left(px(-88)),
                width: px(176),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: px(12),
                ..default()
            },
            Solid,
            above,
        ))
        .with_children(|top| {
            top.spawn((
                at(0.0, -13.0, 176.0, 44.0),
                Picture::frame("clock"),
                Pickable::IGNORE,
            ));
            top.spawn((Clock, label_in(BOLD, "", 19.0, TEXT)));
            if sim.floods() {
                top.spawn((RiverLine, label_in(BOLD, "", 16.0, TEXT)));
            }
        });
    let corner = Node {
        position_type: PositionType::Absolute,
        flex_direction: FlexDirection::Column,
        row_gap: px(12),
        left: px(14),
        top: px(14),
        ..default()
    };
    commands.spawn((HeroColumn, corner, above, Pickable::IGNORE));
    let burger = Node {
        position_type: PositionType::Absolute,
        right: px(14),
        top: px(12),
        width: px(34),
        height: px(30),
        flex_direction: FlexDirection::Column,
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        row_gap: px(4),
        ..default()
    };
    commands
        .spawn((
            pages::Action::Go(Page::Pause),
            About(Tip {
                key: Some(Deed::Menu),
                ..Tip::new("Menu", "")
            }),
            picture_button(burger),
            above,
        ))
        .with_children(|button| {
            for _ in 0..3 {
                let line = Node {
                    width: px(20),
                    height: px(3),
                    ..default()
                };
                button.spawn((line, BackgroundColor(TEXT)));
            }
            button.spawn(rim());
        });
}

/// Every icon that a match can need.
fn icons(data: &GameData) -> Vec<String> {
    let mut all: Vec<String> = [
        "hold",
        "defend",
        "pursue",
        "hold_court",
        "defend_court",
        "pursue_court",
        "bows",
        "blades",
        "poison_blades",
        "poison_volley",
        "level",
        "sell",
        "repair",
        "lock",
    ]
    .map(String::from)
    .to_vec();
    all.extend(data.battalions.keys().cloned());
    all.extend(data.buildings.keys().cloned());
    all.extend(data.upgrades.keys().cloned());
    all.extend(data.powers.keys().cloned());
    let heroes = data.battalions.values().filter_map(|b| b.hero.as_ref());
    let abilities = heroes.flat_map(|hero| &hero.abilities);
    all.extend(abilities.map(|ability| crate::orders::icon_of(&ability.name)));
    all
}

fn add_coin(line: &mut ChildSpawnerCommands) {
    line.spawn((
        Node {
            width: px(21),
            height: px(21),
            border: UiRect::all(px(2)),
            border_radius: BorderRadius::MAX,
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        },
        BorderColor::all(Color::srgb(0.36, 0.20, 0.04)),
        BackgroundGradient::from(LinearGradient::to_bottom(vec![
            ColorStop::auto(Color::srgb(1.0, 0.93, 0.62)),
            ColorStop::auto(Color::srgb(0.92, 0.68, 0.22)),
            ColorStop::auto(Color::srgb(0.62, 0.38, 0.08)),
        ])),
        children![(
            Node {
                width: px(6),
                height: px(6),
                ..default()
            },
            UiTransform::from_rotation(Rot2::degrees(45.0)),
            BackgroundColor(Color::srgb(0.50, 0.29, 0.05)),
        )],
    ));
}

/// Larger in larger windows, so that it always covers as much of them.
fn scale(window: Vec2) -> f32 {
    (window / DESIGN).min_element().max(0.1)
}

fn fit_window(camera: Option<Single<&Camera, With<IsDefaultUiCamera>>>, mut ui: ResMut<UiScale>) {
    if let Some(size) = camera.and_then(|camera| camera.logical_target_size()) {
        let wanted = scale(size);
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

/// With a comma after the thousands.
pub fn number(number: u32) -> String {
    if number < 1000 {
        number.to_string()
    } else {
        format!("{},{:03}", number / 1000, number % 1000)
    }
}

fn minutes(ticks: u32) -> String {
    let seconds = ticks.div_ceil(TICKS_PER_SECOND);
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

fn write_money(
    current: Res<Match>,
    mut money: Single<&mut Text, (With<Money>, Without<Army>)>,
    army: Single<(&mut Text, &mut TextColor), (With<Army>, Without<Money>)>,
) {
    write(&mut money, number(current.0.money(PLAYER)));
    let points = current.0.command_points(PLAYER);
    let (mut text, mut color) = army.into_inner();
    write(&mut text, format!("{}/{}", points.used, points.allowed));
    let full = points.used >= points.allowed;
    color.set_if_neq(TextColor(if full { WARNING } else { TEXT }));
}

fn write_clock(current: Res<Match>, mut clock: Single<&mut Text, With<Clock>>) {
    let seconds = (current.0.tick() / u64::from(TICKS_PER_SECOND)) as u32;
    write(&mut clock, minutes(seconds * TICKS_PER_SECOND));
}

fn about_river(forecast: Forecast) -> String {
    let time = minutes(forecast.left);
    match (forecast.now, forecast.next) {
        (River::Flood, _) => format!("Fords flooded for {time}"),
        (River::Ice, _) => format!("Ice breaks in {time}"),
        (_, River::Ice) => format!("River freezes in {time}"),
        _ => format!("Fords flood in {time}"),
    }
}

fn write_river(
    current: Res<Match>,
    line: Option<Single<(&mut Text, &mut TextColor), With<RiverLine>>>,
) {
    let Some(line) = line else { return };
    let (mut text, mut color) = line.into_inner();
    let forecast = current.0.river();
    write(&mut text, about_river(forecast));
    let is_near = forecast.nearness > Fx::ZERO;
    color.set_if_neq(TextColor(if is_near { WARNING } else { TEXT }));
}

/// The box for what is said, above the orders.
fn add_tip(frame: &mut ChildSpawnerCommands) {
    let place = Node {
        position_type: PositionType::Absolute,
        left: px(782),
        bottom: px(178),
        width: px(300),
        flex_direction: FlexDirection::Column,
        row_gap: px(4),
        padding: UiRect::axes(px(22), px(18)),
        ..default()
    };
    frame
        .spawn((
            TipBox,
            place,
            Skin::Tip,
            Pickable::IGNORE,
            Visibility::Hidden,
        ))
        .with_children(|tip| {
            tip.spawn(Node {
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::End,
                column_gap: px(10),
                ..default()
            })
            .with_children(|line| {
                line.spawn((TipPart::Name, label_in(TITLE, "", 21.0, HEADING)));
                line.spawn((TipPart::Price, label_in(BOLD, "", 18.0, GOLD)));
            });
            let line = Node {
                height: px(1),
                ..default()
            };
            let gold = Color::srgb(0.79, 0.60, 0.27);
            let fades = LinearGradient::to_right(vec![
                ColorStop::auto(gold),
                ColorStop::auto(gold.with_alpha(0.0)),
            ]);
            tip.spawn((line, BackgroundGradient::from(fades)));
            tip.spawn((TipPart::Text, label("", 16.0, TEXT)));
            let sky = Color::srgb(0.50, 0.85, 1.0);
            tip.spawn((TipPart::Why, label("", 16.0, sky)));
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "looks at everything that can be told about"
)]
fn show_tip(
    buttons: Query<(&Hovered, &About, &InheritedVisibility)>,
    interface: Interface,
    window: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    current: Res<Match>,
    settings: Option<Res<Settings>>,
    tip: Single<&mut Visibility, With<TipBox>>,
    mut parts: Query<(&TipPart, &mut Text, &mut Node)>,
    mut shown: PerMatch<Option<Tip>>,
) {
    let mut pointed = buttons.iter().filter(|(hovered, ..)| hovered.get());
    let about = pointed.find(|(.., visible)| visible.get());
    let mut about = about.map(|(_, about, _)| about.0.clone());
    if about.is_none()
        && !interface.is_under_pointer()
        && let (Ok(window), Ok((camera, eye))) = (window.single(), camera.single())
        && let Some(pointer) = window.cursor_position()
        && let Ok(ray) = camera.viewport_to_world(eye, pointer)
    {
        about = about_place(&current.0, ray);
    }
    let shown = shown.get();
    if *shown == about {
        return;
    }
    *tip.into_inner() = match &about {
        Some(_) => Visibility::Inherited,
        None => Visibility::Hidden,
    };
    if let Some(about) = &about {
        for (part, mut text, mut node) in &mut parts {
            let words = match part {
                TipPart::Name => about.name.clone(),
                TipPart::Price => about.price.clone(),
                TipPart::Text => with_key(about, &keys_of(settings.as_deref())),
                TipPart::Why => about.why.clone(),
            };
            node.display = if words.is_empty() {
                Display::None
            } else {
                Display::Flex
            };
            write(&mut text, words);
        }
    }
    *shown = about;
}

/// The keys the player chose, or those there are at first.
pub fn keys_of(settings: Option<&Settings>) -> Keys {
    settings.map_or_else(Keys::default, |settings| settings.keys.clone())
}

/// What a tip says, and the key.
fn with_key(about: &Tip, keys: &Keys) -> String {
    let Some(deed) = about.key else {
        return about.text.clone();
    };
    let key = format!("Key: {}.", keys.name(deed));
    format!("{} {key}", about.text).trim_start().into()
}

/// What an outpost or a lair along a line of sight is for.
fn about_place(sim: &Sim, ray: Ray3d) -> Option<Tip> {
    let neutral = |b: &Building| b.stats().faction == Faction::Neutral;
    let building = sim
        .view(PLAYER)
        .building(building_where(sim, ray, neutral)?)?;
    let stats = building.stats();
    Some(Tip::new(&stats.name, &about_building(sim.data(), stats)))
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
    sentences(&uses)
}

/// Joins them, each with its full stop.
pub fn sentences(parts: &[String]) -> String {
    let parts = parts.iter().map(|part| format!("{part}."));
    parts.collect::<Vec<_>>().join(" ")
}

/// What a building is working on.
pub fn study_name(sim: &Sim, study: &Study) -> String {
    let stats = study.upgrade.as_ref().map(|u| sim.data().upgrades.get(u));
    match stats {
        Some(stats) => stats.map_or(String::new(), |stats| stats.name.clone()),
        None => "Next level".into(),
    }
}

/// A battalion's name in the data, which is also its picture's.
fn kind_of<'a>(data: &'a GameData, battalion: &Battalion) -> &'a str {
    let name = &battalion.stats().name;
    let mut kinds = data.battalions.iter();
    kinds
        .find(|(_, stats)| stats.name == *name)
        .map_or("", |(kind, _)| kind)
}

/// The picture and the name of something that a building trains or studies.
fn work_name(sim: &Sim, study: &Study) -> (String, String) {
    let icon = study.upgrade.clone().unwrap_or_else(|| "level".into());
    (icon, study_name(sim, study))
}

/// What the frame shows now.
fn look(sim: &Sim, selection: &Selection, placing: Option<&str>) -> Shown {
    if let Some(building) = selected(sim, selection) {
        let queue = building.queue().iter().map(|training| {
            let stats = sim.data().battalions.get(&training.kind);
            let name = stats.map_or(String::new(), |stats| stats.name.clone());
            (training.kind.clone(), name)
        });
        return Shown {
            icon: building.kind().into(),
            name: building.stats().name.clone(),
            level: (!building.stats().ranks.is_empty()).then(|| building.rank() + 1),
            middle: Content::Building {
                id: building.id(),
                finished: building.is_finished(),
                study: building.study().map(|study| work_name(sim, study)),
                queue: queue.collect(),
            },
        };
    }
    let mut chosen: Vec<&Battalion> = selection
        .battalions()
        .iter()
        .filter_map(|&id| sim.battalion(id))
        .collect();
    // Heroes first. The others stay in their order.
    chosen.sort_by_key(|battalion| !battalion.is_hero());
    let Some(first) = chosen.first() else {
        let (icon, name) = match side(sim) {
            Faction::HollowCourt => ("heartwood", "The Hollow Court"),
            _ => ("bridgehold", "The Valemark"),
        };
        return Shown {
            icon: icon.into(),
            name: name.into(),
            level: None,
            middle: Content::Nothing,
        };
    };
    let rank = (first.rank() > 0).then(|| first.rank() + 1);
    let placing = placing.and_then(|kind| sim.data().buildings.get(kind));
    Shown {
        icon: kind_of(sim.data(), first).into(),
        name: first.stats().name.clone(),
        level: first.level().map(|level| level as usize).or(rank),
        middle: match (placing, chosen.len()) {
            (Some(stats), _) => Content::Placing(stats.name.clone()),
            (None, 1) => Content::Alone(first.id()),
            _ => Content::Army(chosen.iter().map(|b| b.id()).collect()),
        },
    }
}

fn show_selection(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    placing: Option<Res<Placing>>,
    settings: Option<Res<Settings>>,
    portrait: Single<Entity, With<Portrait>>,
    name: Single<&Children, With<Name>>,
    middle: Single<Entity, With<Middle>>,
    mut texts: Query<&mut Text>,
    mut shown: PerMatch<Option<Shown>>,
) {
    let sim = &current.0;
    let placing = placing.as_ref().and_then(|placing| placing.kind());
    let next = look(sim, &selection, placing);
    let shown = shown.get();
    let has_new_keys = settings
        .as_ref()
        .is_some_and(|settings| settings.is_changed());
    if shown.as_ref() == Some(&next) && !has_new_keys {
        return;
    }
    let keys = keys_of(settings.as_deref());
    if let Some(Ok(mut text)) = name.first().map(|&line| texts.get_mut(line)) {
        write(&mut text, next.name.clone());
    }
    let mut portrait = commands.entity(*portrait);
    portrait.despawn_children().with_children(|place| {
        // The picture is square, and the place is higher than it is wide.
        place
            .spawn(Node {
                overflow: Overflow::clip(),
                ..cover()
            })
            .with_child((
                Node {
                    width: px(124),
                    height: px(124),
                    flex_shrink: 0.0,
                    ..default()
                },
                Picture::icon(&next.icon),
            ));
        place.spawn(rim());
        if let Some(level) = next.level {
            let place_of = at(39.0, 103.0, 24.0, 24.0);
            let purple = Color::srgb(0.50, 0.31, 0.85);
            let number = label_in(BOLD, &level.to_string(), 18.0, Color::WHITE);
            look::diamond(place, place_of, purple, number);
        }
    });
    let mut middle = commands.entity(*middle);
    middle
        .despawn_children()
        .with_children(|panel| fill_middle(panel, sim, &next.middle, &keys));
    *shown = Some(next);
}

fn fill_middle(panel: &mut ChildSpawnerCommands, sim: &Sim, content: &Content, keys: &Keys) {
    match content {
        Content::Nothing => {
            let first = "Click a battalion or a building to select it. Drag a box for several.";
            panel.spawn(label(first, 14.0, FAINT));
            let [away, left, back, right, turn, other] = [
                Deed::MoveAway,
                Deed::MoveLeft,
                Deed::MoveBack,
                Deed::MoveRight,
                Deed::TurnLeft,
                Deed::TurnRight,
            ]
            .map(|deed| keys.name(deed));
            let view = format!(
                "{away} {left} {back} {right} or the window's edges move the view, \
                 {turn} and {other} turn it, and the wheel zooms."
            );
            panel.spawn(label(&view, 14.0, FAINT));
        }
        Content::Placing(name) => {
            let first = format!("Placing: {name}");
            panel.spawn(label_in(BOLD, &first, 16.0, TEXT));
            let how = "Click where it should stand, and they go there and build it.";
            panel.spawn(label(how, 14.0, TEXT));
            let [turn, another] =
                [Deed::TurnBuilding, Deed::PlaceAnother].map(|deed| keys.name(deed));
            let how = format!("{turn} turns it, {another} places another, Escape cancels.");
            panel.spawn(label(&how, 14.0, FAINT));
        }
        Content::Alone(id) => {
            let Some(battalion) = sim.battalion(*id) else {
                return;
            };
            health_bar(panel, Measure::Health(*id), 20.0);
            if let Some((measure, color)) = second_bar(sim, battalion) {
                thin_bar(panel, measure, color, 8.0);
            }
            panel.spawn((Measure::Description(*id), label("", 14.0, TEXT)));
        }
        Content::Army(all) => show_cards(panel, sim, all),
        Content::Building {
            id,
            finished,
            study,
            queue,
        } => {
            show_work(panel, *id, *finished, study.as_ref(), queue);
            health_bar(panel, Measure::Building(*id), 17.0);
        }
    }
}

/// What a battalion's second bar shows: what heroes have learned, or the morale of others.
fn second_bar(sim: &Sim, battalion: &Battalion) -> Option<(Measure, Metal)> {
    let id = battalion.id();
    if battalion.is_hero() {
        Some((Measure::Learned(id), LEARNED))
    } else if sim.house_rules().morale {
        Some((Measure::Morale(id), WORK))
    } else {
        None
    }
}

fn thin_bar(parent: &mut ChildSpawnerCommands, measure: Measure, look: Metal, height: f32) {
    let place = Node {
        width: percent(100),
        height: px(height),
        flex_shrink: 0.0,
        ..default()
    };
    gauge(parent, measure, look, place);
}

/// A bar with the numbers on it.
fn health_bar(parent: &mut ChildSpawnerCommands, measure: Measure, height: f32) {
    let place = Node {
        width: percent(100),
        height: px(height),
        flex_shrink: 0.0,
        ..default()
    };
    parent.spawn(place).with_children(|bar| {
        gauge(bar, (measure, Wounds { hurt: false }), HEALTHY, cover());
        bar.spawn(cover())
            .with_child((measure, label_in(BOLD, "", 15.0, Color::WHITE)));
    });
}

fn show_cards(panel: &mut ChildSpawnerCommands, sim: &Sim, all: &[BattalionId]) {
    let large = all.len() <= LARGE_CARDS;
    let (width, height) = if large { (58.0, 62.0) } else { (34.0, 44.0) };
    let room = if large { LARGE_CARDS } else { SMALL_CARDS };
    // The last place tells how many don't fit.
    let shown = if all.len() > room {
        room - 1
    } else {
        all.len()
    };
    let row = Node {
        flex_wrap: FlexWrap::Wrap,
        column_gap: px(4),
        row_gap: px(4),
        ..default()
    };
    panel.spawn(row).with_children(|row| {
        for (place, &id) in all[..shown].iter().enumerate() {
            let Some(battalion) = sim.battalion(id) else {
                continue;
            };
            let tip = Tip::new(
                &battalion.stats().name,
                "Click to select only these. With Shift, leaves them out.",
            );
            let node = Node {
                width: px(width),
                height: px(height),
                ..default()
            };
            let mut card = row.spawn((Card(id), About(tip), picture_button(node)));
            if large && place == 0 {
                card.insert(Outline::new(px(2), Val::ZERO, GOLD));
            }
            let picture = Node {
                height: px(height - 7.0),
                ..cover()
            };
            card.with_children(|card| {
                let clip = Node {
                    overflow: Overflow::clip(),
                    ..picture.clone()
                };
                let square = Node {
                    width: px(height - 7.0),
                    height: px(height - 7.0),
                    min_width: percent(100),
                    flex_shrink: 0.0,
                    ..default()
                };
                card.spawn(clip)
                    .with_child((square, Picture::icon(kind_of(sim.data(), battalion))));
                card.spawn(rim()).insert(picture);
                let corner = Node {
                    position_type: PositionType::Absolute,
                    right: px(3),
                    bottom: px(6),
                    ..default()
                };
                let size = if large { 16.0 } else { 13.0 };
                card.spawn((corner, Pickable::IGNORE)).with_child((
                    Measure::Soldiers(id),
                    label_in(BOLD, "", size, Color::WHITE),
                ));
                let bar = Node {
                    position_type: PositionType::Absolute,
                    bottom: px(0),
                    width: percent(100),
                    height: px(6),
                    ..default()
                };
                let filled = (Measure::Health(id), Wounds { hurt: false });
                gauge(card, filled, HEALTHY, bar);
            });
        }
        if shown < all.len() {
            let more = format!("+{}", all.len() - shown);
            row.spawn(Node {
                width: px(width),
                height: px(height),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            })
            .with_child(label_in(BOLD, &more, 16.0, TEXT));
        }
    });
    if large && let Some(first) = all.first().and_then(|&id| sim.battalion(id)) {
        health_bar(panel, Measure::Health(first.id()), 17.0);
        if let Some((measure, color)) = second_bar(sim, first) {
            thin_bar(panel, measure, color, 6.0);
        }
    }
}

/// What a building works on. The first is large, and a click on any cancels it.
/// How the work on a building goes. Once it is finished, what it is for.
fn status(sim: &Sim, building: &Building) -> String {
    if building.is_finished() {
        return about_building(sim.data(), building.stats());
    }
    let done = (building.progress().to_f32() * 100.0).floor();
    let id = Some(building.id());
    let has_builder = sim.battalions().iter().any(|b| b.works_on() == id);
    if has_builder || !building.needs_builder() {
        format!("Building: {done}%")
    } else {
        format!("Building: {done}%, needs a builder")
    }
}

fn show_work(
    panel: &mut ChildSpawnerCommands,
    id: BuildingId,
    finished: bool,
    study: Option<&(String, String)>,
    queue: &[(String, String)],
) {
    let rest = Node {
        height: px(66),
        flex_shrink: 0.0,
        ..default()
    };
    if !finished {
        panel
            .spawn(Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(8),
                ..rest
            })
            .with_children(|lines| {
                lines.spawn((Measure::Status(id), label("", 15.0, TEXT)));
                thin_bar(lines, Measure::Progress(id, Work::Itself), WORK, 12.0);
            });
        return;
    }
    let study = study.map(|(icon, name)| (Action::StopResearch(id), Work::Study, icon, name));
    let queue = queue.iter().enumerate();
    let queue =
        queue.map(|(place, (icon, name))| (Action::Cancel(id, place), Work::Training, icon, name));
    let all: Vec<_> = study.into_iter().chain(queue).collect();
    let Some(((_, work, _, name), waiting)) = all.split_first() else {
        panel
            .spawn(rest)
            .with_child((Measure::Status(id), label("", 14.0, TEXT)));
        return;
    };
    let tip = |name: &str| About(Tip::new(name, "Click to cancel. All its money comes back."));
    let picture = |parent: &mut ChildSpawnerCommands, place: usize, side: f32| {
        let (action, work, icon, name) = &all[place];
        let node = Node {
            width: px(side),
            height: px(side),
            flex_shrink: 0.0,
            ..default()
        };
        parent
            .spawn((action.clone(), tip(name), picture_button(node)))
            .with_children(|button| {
                button.spawn((cover(), Picture::icon(icon)));
                button.spawn(rim());
                // Trained while the study goes on.
                if place == 1 && all[0].1 != *work {
                    let bar = Node {
                        position_type: PositionType::Absolute,
                        bottom: px(0),
                        width: percent(100),
                        height: px(5),
                        ..default()
                    };
                    gauge(button, Measure::Progress(id, *work), WORK, bar);
                }
            });
    };
    let row = Node {
        column_gap: px(10),
        ..rest
    };
    panel.spawn(row).with_children(|row| {
        picture(row, 0, 62.0);
        let lines = Node {
            flex_grow: 1.0,
            flex_direction: FlexDirection::Column,
            row_gap: px(5),
            ..default()
        };
        row.spawn(lines).with_children(|lines| {
            lines
                .spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    ..default()
                })
                .with_children(|line| {
                    line.spawn(label_in(BOLD, name, 15.0, TEXT));
                    let left = label("", 15.0, TEXT);
                    line.spawn((Measure::Progress(id, *work), left));
                });
            thin_bar(lines, Measure::Progress(id, *work), WORK, 9.0);
            lines
                .spawn(Node {
                    column_gap: px(5),
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|line| {
                    for place in 1..=waiting.len().min(QUEUE) {
                        picture(line, place, 26.0);
                    }
                    if waiting.is_empty() {
                        line.spawn(label("Click the picture to cancel", 14.0, FAINT));
                    }
                });
        });
    });
}

fn show_groups(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    settings: Option<Res<Settings>>,
    row: Single<Entity, With<GroupRow>>,
    mut shown: PerMatch<Option<(Vec<(usize, String, bool)>, usize, Option<&'static str>)>>,
) {
    let sim = &current.0;
    let groups: Vec<(usize, String, bool)> = selection
        .groups()
        .filter_map(|(number, group)| {
            let there = group.iter().filter_map(|&id| sim.battalion(id));
            // The kind with the most battalions stands for the group.
            let kinds: Vec<&str> = there.map(|b| kind_of(sim.data(), b)).collect();
            let most = |kind: &&&str| kinds.iter().filter(|other| other == kind).count();
            let kind = kinds.iter().max_by_key(most)?;
            Some((number, kind.to_string(), *group == *selection.battalions()))
        })
        .collect();
    let key = keys_of(settings.as_deref()).short(Deed::IdleBuilder);
    let next = (groups, idle_builders(sim).count(), key);
    let shown = shown.get();
    if shown.as_ref() == Some(&next) {
        return;
    }
    let (groups, idle, key) = &next;
    let count = groups.len() + usize::from(*idle > 0);
    let gaps = GROUPS.1 * count.saturating_sub(1) as f32;
    let width = ((GROUPS.0 - gaps) / count.max(1) as f32).min(40.0);
    let node = || Node {
        width: px(width),
        height: px(30),
        overflow: Overflow::clip(),
        ..default()
    };
    let picture = |button: &mut ChildSpawnerCommands, kind: &str, key: Option<&str>| {
        let square = Node {
            width: px(40),
            height: px(40),
            flex_shrink: 0.0,
            ..default()
        };
        button
            .spawn(cover())
            .with_child((square, Picture::icon(kind)));
        button.spawn(rim());
        if let Some(key) = key {
            button.spawn(key_mark(key));
        }
    };
    commands
        .entity(*row)
        .despawn_children()
        .with_children(|row| {
            for (number, kind, chosen) in groups {
                let name = format!("Group {number}");
                let about = Tip::new(&name, "Click to select it. Ctrl and its number save one.");
                let mut button =
                    row.spawn((GroupButton(*number), About(about), picture_button(node())));
                if *chosen {
                    button.insert(Outline::new(px(2), Val::ZERO, GOLD));
                }
                button.with_children(|button| picture(button, kind, Some(&number.to_string())));
            }
            if *idle > 0 {
                let kind = idle_builders(sim)
                    .next()
                    .map_or("", |b| kind_of(sim.data(), b));
                let about = Tip {
                    key: Some(Deed::IdleBuilder),
                    ..Tip::new(
                        &format!("{idle} with nothing to do"),
                        "Selects the next builder, who can then build.",
                    )
                };
                row.spawn((IdleButton, About(about), picture_button(node())))
                    .with_children(|button| {
                        picture(button, kind, *key);
                        let corner = Node {
                            position_type: PositionType::Absolute,
                            right: px(3),
                            bottom: px(0),
                            ..default()
                        };
                        button
                            .spawn((corner, Pickable::IGNORE))
                            .with_child(label_in(BOLD, &idle.to_string(), 15.0, Color::WHITE));
                    });
            }
        });
    *shown = Some(next);
}

fn show_heroes(
    mut commands: Commands,
    current: Res<Match>,
    column: Single<Entity, With<HeroColumn>>,
    mut shown: PerMatch<Vec<BattalionId>>,
) {
    let shown = shown.get();
    let sim = &current.0;
    let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
    let heroes: Vec<&Battalion> = own.filter(|b| b.is_hero()).collect();
    if heroes
        .iter()
        .map(|hero| hero.id())
        .eq(shown.iter().copied())
    {
        return;
    }
    *shown = heroes.iter().map(|hero| hero.id()).collect();
    let mut column = commands.entity(*column);
    column.despawn_children().with_children(|column| {
        for hero in heroes {
            let id = hero.id();
            let about = "Click to select them, and again to see where they are.";
            let node = Node {
                width: px(62),
                height: px(72),
                ..default()
            };
            column
                .spawn((
                    HeroButton(id),
                    About(Tip::new(&hero.stats().name, about)),
                    picture_button(node),
                ))
                .insert(Outline::new(
                    px(2),
                    Val::ZERO,
                    Color::srgb(0.79, 0.60, 0.27),
                ))
                .with_children(|button| {
                    let picture = Node {
                        height: px(62),
                        ..cover()
                    };
                    button.spawn((picture, Picture::icon(kind_of(sim.data(), hero))));
                    button.spawn(rim());
                    let corner = Node {
                        position_type: PositionType::Absolute,
                        right: px(4),
                        bottom: px(9),
                        ..default()
                    };
                    button
                        .spawn((corner, Pickable::IGNORE))
                        .with_child((Measure::Soldiers(id), label_in(BOLD, "", 19.0, GOLD)));
                    let bar = Node {
                        position_type: PositionType::Absolute,
                        bottom: px(0),
                        width: percent(100),
                        height: px(9),
                        ..default()
                    };
                    let filled = (Measure::Health(id), Wounds { hurt: false });
                    gauge(button, filled, HEALTHY, bar);
                });
        }
    });
}

/// How much health a battalion has, and how much with nobody hurt or fallen.
pub fn health(battalion: &Battalion) -> (f32, f32) {
    let stats = battalion.stats();
    let left = battalion.soldiers().iter().map(|s| s.health.to_f32()).sum();
    (left, stats.health.to_f32() * stats.soldiers as f32)
}

/// Seconds until a building is done with something.
fn time_left(building: &Building, data: &GameData, work: Work) -> Option<f32> {
    let left = |progress: Fx| 1.0 - progress.to_f32();
    let rank = building.rank().checked_sub(1);
    let speed = rank.map_or(100, |rank| building.stats().ranks[rank].speed);
    let seconds = match work {
        Work::Itself => return None,
        Work::Training => {
            let first = building.queue().first()?;
            data.battalions.get(&first.kind)?.train_time.to_f32() * left(first.progress())
        }
        Work::Study => {
            let study = building.study()?;
            let time = match &study.upgrade {
                Some(upgrade) => data.upgrades.get(upgrade)?.research_time,
                None => building.next_rank()?.time,
            };
            time.to_f32() * left(study.progress())
        }
    };
    Some(seconds * 100.0 / speed as f32)
}

impl Measure {
    /// How full a bar is, from 0 to 1.
    fn share(self, sim: &Sim) -> Option<f32> {
        let share = match self {
            Self::Health(id) => {
                let (left, full) = health(sim.battalion(id)?);
                left / full
            }
            Self::Learned(id) => sim.battalion(id)?.learned()?.to_f32(),
            Self::Morale(id) => {
                let battalion = sim.battalion(id)?;
                battalion.morale().to_f32() / battalion.full_morale().to_f32()
            }
            Self::Building(id) => {
                let building = sim.building(id)?;
                building.health().to_f32() / building.full_health().to_f32()
            }
            Self::Progress(id, work) => {
                let building = sim.building(id)?;
                match work {
                    Work::Itself => building.progress(),
                    Work::Study => building.study()?.progress(),
                    Work::Training => building.queue().first()?.progress(),
                }
                .to_f32()
            }
            Self::Soldiers(_) | Self::Description(_) | Self::Status(_) => return None,
        };
        Some(share.clamp(0.0, 1.0))
    }

    fn words(self, sim: &Sim) -> Option<String> {
        let of = |left: f32, full: f32| {
            let numbers = [left, full].map(|n| number(n.ceil() as u32));
            numbers.join(" / ")
        };
        match self {
            Self::Soldiers(id) => {
                let battalion = sim.battalion(id)?;
                let level = battalion.level();
                Some(level.map_or_else(
                    || battalion.soldiers().len().to_string(),
                    |level| level.to_string(),
                ))
            }
            Self::Description(id) => Some(description(sim, sim.battalion(id)?)),
            Self::Health(id) => {
                let (left, full) = health(sim.battalion(id)?);
                Some(of(left, full))
            }
            Self::Building(id) => {
                let building = sim.building(id)?;
                let (left, full) = (building.health(), building.full_health());
                Some(of(left.to_f32(), full.to_f32()))
            }
            Self::Status(id) => Some(status(sim, sim.building(id)?)),
            Self::Progress(id, work) => {
                let left = time_left(sim.building(id)?, sim.data(), work)?;
                Some(format!("{:.0} s left", left.ceil()))
            }
            Self::Learned(_) | Self::Morale(_) => None,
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
    mut bars: Query<
        (
            &Measure,
            &mut Node,
            Option<(&mut Wounds, &mut BackgroundGradient)>,
        ),
        Without<Text>,
    >,
) {
    for (measure, mut text) in &mut texts {
        if let Some(words) = measure.words(&current.0) {
            write(&mut text, words);
        }
    }
    for (measure, mut node, wounds) in &mut bars {
        let Some(share) = measure.share(&current.0) else {
            continue;
        };
        let width = percent(share * 100.0);
        if node.width != width {
            node.width = width;
        }
        if let Some((mut wounds, mut look)) = wounds
            && wounds.hurt != (share < 0.5)
        {
            wounds.hurt = !wounds.hurt;
            *look = metal(if wounds.hurt { HURT } else { HEALTHY });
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

fn pick_group(click: On<Activate>, buttons: Query<&GroupButton>, mut selection: ResMut<Selection>) {
    if let Ok(&GroupButton(number)) = buttons.get(click.entity) {
        selection.recall_group(number);
    }
}

fn pick_hero(
    click: On<Activate>,
    buttons: Query<&HeroButton>,
    current: Res<Match>,
    mut selection: ResMut<Selection>,
    goal: Option<ResMut<Goal>>,
) {
    let Ok(&HeroButton(id)) = buttons.get(click.entity) else {
        return;
    };
    let chosen = selection.battalions().iter().eq([&id]);
    if chosen
        && let Some(hero) = current.0.battalion(id)
        && let Some(mut goal) = goal
    {
        let at = hero.position();
        goal.look_at(Vec2::new(at.x.to_f32(), at.y.to_f32()), current.0.map());
    }
    selection.only(id);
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
        let stats = sim.battalion(id).unwrap().stats();
        let full = number(stats.health.to_f32() as u32 * 15);
        let health = Measure::Health(id).words(&sim).unwrap();
        assert_eq!(health, format!("{full} / {full}"));
        assert_eq!(Measure::Soldiers(id).words(&sim).unwrap(), "15");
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
    fn covers_as_much_of_every_window() {
        assert_eq!(scale(DESIGN), 1.0);
        assert_eq!(scale(SMALLEST), SMALLEST.x / DESIGN.x);
        assert_eq!(scale(DESIGN * 2.0), 2.0);
        // A wide window has no more height for it, and a high one no more width.
        assert_eq!(scale(Vec2::new(3840.0, 810.0)), 1.0);
        assert_eq!(scale(Vec2::new(1440.0, 2000.0)), 1.0);
    }

    #[test]
    fn a_building_says_what_it_is_for_once_it_is_finished() {
        let mut sim = crate::first_match();
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "millstead", near, 0).unwrap();
        let (builders, kind) = (vec![], "millstead".into());
        let build = cairnhold_sim::Command::Build {
            builders,
            kind,
            site,
        };
        sim.order(PLAYER, build);
        sim.step();
        let new = sim.buildings().iter().find(|b| !b.is_finished());
        if let Some(new) = new {
            assert_eq!(status(&sim, new), "Building: 0%, needs a builder");
        }
        let finished = sim.found(PLAYER, "muster_hall", {
            sim.nearest_site(PLAYER, "muster_hall", near, 0).unwrap()
        });
        let finished = sim.building(finished.unwrap()).unwrap();
        let about = about_building(sim.data(), finished.stats());
        assert_eq!(status(&sim, finished), about);
    }

    #[test]
    fn large_numbers_have_a_comma() {
        let written = [0, 999, 1000, 2624, 12_050].map(number);
        assert_eq!(written, ["0", "999", "1,000", "2,624", "12,050"]);
    }

    #[test]
    fn there_is_a_picture_for_everything() {
        let data = GameData::builtin().unwrap();
        for name in icons(&data) {
            let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/interface/icons");
            let file = std::fs::read(format!("{folder}/{name}.jpg"));
            let file = file.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(file.starts_with(&[0xff, 0xd8]), "{name} isn't a JPEG");
        }
    }

    #[test]
    fn heroes_come_first_and_give_the_frame_their_name() {
        let mut sim = crate::first_match();
        let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
        let mut all: Vec<_> = own.map(|b| b.id()).collect();
        let stats = sim.data().battalions["ysolde_fenn"].clone();
        let at = sim.battalions()[0].position();
        let hero = sim.spawn(PLAYER, &stats, at, cairnhold_sim::Vec2::from_ints(0, 1));
        all.push(hero);
        let shown = look(&sim, &Selection::of(all.clone()), None);
        assert_eq!((shown.icon.as_str(), shown.level), ("ysolde_fenn", Some(1)));
        let Content::Army(cards) = shown.middle else {
            panic!("{shown:?}");
        };
        assert_eq!((cards[0], cards.len()), (hero, all.len()));
        let shown = look(&sim, &Selection::of([hero]), None);
        assert_eq!(shown.middle, Content::Alone(hero));
        let shown = look(&sim, &Selection::default(), None);
        assert_eq!(shown.name, "The Valemark");
    }

    #[test]
    fn tells_how_long_training_takes() {
        let mut sim = crate::first_match();
        sim.grant(PLAYER, 5000);
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "muster_hall", near, 0).unwrap();
        let building = sim.found(PLAYER, "muster_hall", site).unwrap();
        let kind = "bridgeward".into();
        sim.order(PLAYER, cairnhold_sim::Command::Train { building, kind });
        sim.step();
        let work = Measure::Progress(building, Work::Training);
        let time = sim.data().battalions["bridgeward"].train_time.to_f32();
        assert_eq!(work.words(&sim), Some(format!("{time} s left")));
        for _ in 0..5 * TICKS_PER_SECOND {
            sim.step();
        }
        assert_eq!(work.words(&sim), Some(format!("{} s left", time - 5.0)));
        assert_eq!(Measure::Progress(building, Work::Study).words(&sim), None);
    }

    #[test]
    fn a_card_selects_only_its_battalion() {
        let sim = crate::first_match();
        let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
        let own: Vec<_> = own.map(|b| b.id()).collect();
        let mut app = App::new();
        app.insert_resource(Selection::of(own.clone()))
            .insert_resource(Match::new(sim))
            .init_resource::<UiScale>()
            .add_plugins(HudPlugin);
        app.world_mut().run_schedule(MakeWorld);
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
        assert_eq!(cards.iter(world).count(), 0, "one alone needs no card");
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
