//! The title screen, the choices for a new match, and the menu that pauses a match.

use bevy::{asset::LoadState, picking::hover::Hovered, prelude::*, ui_widgets::Activate};
use cairnhold_ai::Skill;
use cairnhold_sim::{Faction, Place};

use crate::{
    Match, library,
    library::Library,
    loading::Loading,
    look::{
        BOLD, FAINT, HEADING, Picture, Skin, TEXT, TITLE, button_of, cover, label, label_in,
        picture_button, soft_rim,
    },
    matches::{self, Lasting, Terms, place_name, side_name},
    menu::{self, Menu, Page},
    records::{Entry, Kind, clock},
    replay::Watching,
    saving::Keeper,
};

/// The width and height that the pages are laid out for.
const DESIGN: Vec2 = Vec2::new(1440.0, 810.0);
/// Around a side that is chosen.
const GLOW: Color = Color::srgb(1.0, 0.66, 0.23);
/// The size of the picture of a side.
const CARD: Vec2 = Vec2::new(330.0, 470.0);
const NEARLY_BLACK: Color = Color::srgb(0.043, 0.055, 0.043);

pub struct PagesPlugin;

/// What a button on a page does.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Leaves the match, if there is one, for pages that have none behind them.
    Go(Page),
    Begin,
    Quit,
    Side(Faction),
    Enemy(Faction),
    Place(Place),
    Skill(Skill),
    Morale,
    Floods,
}

/// What the next match will have.
#[derive(Resource, Default)]
pub struct Plan(pub Terms);

/// The whole of a page.
#[derive(Component)]
pub struct Root;

/// Hidden until the picture behind it has been read, so that nothing pops up.
#[derive(Component)]
pub struct Curtain;

/// A picture behind a page, and its width for each unit of height.
#[derive(Component)]
struct Backdrop {
    ratio: f32,
    /// Whether it covers the window. Otherwise it is only as high, and centred.
    covers: bool,
}

/// Shown on what is chosen: a word on a side, or the mark in a box.
#[derive(Component)]
struct Mark(Action);

/// The light around a side that is chosen.
#[derive(Component)]
struct Glow(Action);

/// Says in words what is chosen.
#[derive(Component)]
struct Line;

impl Plugin for PagesPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Plan>().add_observer(act).add_systems(
            Update,
            (show, (fit_backdrops, raise_curtains, mark_choices)).chain(),
        );
    }
}

impl Action {
    /// Whether this is what is chosen now.
    fn is_chosen(self, plan: &Terms) -> bool {
        match self {
            Self::Side(side) => plan.side == side,
            Self::Enemy(side) => plan.enemy == side,
            Self::Place(place) => plan.place == place,
            Self::Skill(skill) => plan.skill == skill,
            Self::Morale => plan.rules.morale,
            Self::Floods => plan.rules.floods,
            Self::Go(_) | Self::Begin | Self::Quit => false,
        }
    }

    fn choose(self, plan: &mut Terms) {
        match self {
            Self::Side(side) => {
                // They change places. For two of the same, choose the enemy after.
                if plan.enemy == side {
                    plan.enemy = plan.side;
                }
                plan.side = side;
            }
            Self::Enemy(side) => plan.enemy = side,
            Self::Place(place) => plan.place = place,
            Self::Skill(skill) => plan.skill = skill,
            Self::Morale => plan.rules.morale ^= true,
            Self::Floods => plan.rules.floods ^= true,
            Self::Go(_) | Self::Begin | Self::Quit => {}
        }
    }
}

fn act(
    click: On<Activate>,
    actions: Query<&Action>,
    loading: Res<Loading>,
    mut menu: ResMut<Menu>,
    mut plan: ResMut<Plan>,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
) {
    let Ok(&action) = actions.get(click.entity) else {
        return;
    };
    match action {
        Action::Go(page) => {
            if page.is_before_a_match() && *loading != Loading::Title {
                commands.queue(matches::leave);
            }
            menu.go(page);
        }
        Action::Begin => {
            menu.go(Page::None);
            let terms = plan.0.clone();
            commands.queue(move |world: &mut World| {
                matches::begin(world, terms, matches::new_seed());
            });
        }
        Action::Quit => {
            exit.write(AppExit::Success);
        }
        choice => choice.choose(&mut plan.0),
    }
}

pub fn show(
    menu: Res<Menu>,
    plan: Res<Plan>,
    terms: Option<Res<Terms>>,
    current: Res<Match>,
    loading: Res<Loading>,
    keeper: Keeper,
    watching: Option<Res<Watching>>,
    mut library: ResMut<Library>,
    roots: Query<Entity, With<Root>>,
    mut shown: Local<Page>,
    mut commands: Commands,
) {
    if *shown == menu.page() {
        return;
    }
    let before = std::mem::replace(&mut *shown, menu.page());
    for root in &roots {
        commands.entity(root).despawn();
    }
    match menu.page() {
        Page::None => {}
        Page::Title => {
            let last = keeper.shelf().autosave();
            page(&mut commands, "title", 3960.0 / 1620.0, false, |page| {
                add_title(page, last.as_ref());
            });
        }
        Page::NewMatch => page(&mut commands, "hall", 16.0 / 9.0, true, |page| {
            add_new_match(page, &plan.0);
        }),
        Page::Load => {
            library.open(keeper.shelf(), Kind::Save);
            let back = if *loading == Loading::Title {
                Page::Title
            } else {
                Page::Pause
            };
            page(&mut commands, "hall", 16.0 / 9.0, true, |page| {
                library::add_list(page, "Load match", back);
            });
        }
        Page::Replays => {
            library.open(keeper.shelf(), Kind::Replay);
            page(&mut commands, "hall", 16.0 / 9.0, true, |page| {
                library::add_list(page, "Replays", Page::Title);
            });
        }
        Page::Save => {
            library.open(keeper.shelf(), Kind::Save);
            let name = keeper.name();
            over_match(&mut commands, 660.0, |panel| {
                library::add_save(panel, &library, &name);
            });
        }
        Page::Pause => {
            let time = clock(current.0.tick());
            let about = terms.map_or(time.clone(), |terms| format!("{}, {time}", terms.words()));
            let saved = library.saved.take().filter(|_| before == Page::Save);
            let after = match (saved, keeper.can_save()) {
                (Some(name), _) => format!("Saved as {name}."),
                (None, true) => "It is saved for Continue when you leave.".into(),
                (None, false) => "The match ends when you leave.".into(),
            };
            over_match(&mut commands, 440.0, |panel| {
                if watching.is_some() {
                    add_pause_of_replay(panel);
                } else {
                    add_pause(panel, &about, keeper.can_save(), &after);
                }
            });
        }
    }
}

fn fit_backdrops(
    camera: Option<Single<&Camera, With<IsDefaultUiCamera>>>,
    ui: Res<UiScale>,
    mut backdrops: Query<(&Backdrop, &mut Node)>,
) {
    let Some(window) = camera.and_then(|camera| camera.logical_target_size()) else {
        return;
    };
    for (backdrop, mut node) in &mut backdrops {
        let size = backdrop.size(window / ui.0);
        let wanted = [px(size.x), px(size.y)];
        if [node.width, node.height] != wanted {
            [node.width, node.height] = wanted;
        }
    }
}

impl Backdrop {
    fn size(&self, window: Vec2) -> Vec2 {
        let height = if self.covers {
            window.y.max(window.x / self.ratio)
        } else {
            window.y
        };
        Vec2::new(height * self.ratio, height)
    }
}

/// A run condition: the open page shows, if there is one.
pub fn shown(curtains: Query<&Visibility, With<Curtain>>) -> bool {
    curtains.iter().all(|shown| *shown != Visibility::Hidden)
}

fn raise_curtains(
    backdrops: Query<&ImageNode, With<Backdrop>>,
    assets: Option<Res<AssetServer>>,
    mut curtains: Query<&mut Visibility, With<Curtain>>,
) {
    let is_read = |picture: &ImageNode| {
        let state = assets.as_ref()?.get_load_state(&picture.image)?;
        Some(matches!(state, LoadState::Loaded | LoadState::Failed(_)))
    };
    if backdrops
        .iter()
        .all(|picture| is_read(picture) == Some(true))
    {
        for mut curtain in &mut curtains {
            curtain.set_if_neq(Visibility::Inherited);
        }
    }
}

fn mark_choices(
    plan: Res<Plan>,
    choices: Query<(Entity, &Action, &Skin)>,
    glows: Query<(Entity, &Glow)>,
    mut marks: Query<(&Mark, &mut Visibility)>,
    mut lines: Query<&mut Text, With<Line>>,
    mut commands: Commands,
) {
    if !plan.is_changed() {
        return;
    }
    for (button, action, skin) in &choices {
        let wanted = skin_of(*action, &plan.0);
        if *skin != Skin::Main && *skin != wanted {
            commands.entity(button).try_insert(wanted);
        }
    }
    for (glow, side) in &glows {
        commands.entity(glow).try_insert(light(side.0, &plan.0));
    }
    for (mark, mut shown) in &mut marks {
        shown.set_if_neq(shown_if(mark.0.is_chosen(&plan.0)));
    }
    for mut line in &mut lines {
        line.0 = plan.0.sides();
    }
}

fn skin_of(action: Action, plan: &Terms) -> Skin {
    if action.is_chosen(plan) {
        Skin::Chosen
    } else {
        Skin::Stone
    }
}

fn shown_if(is_shown: bool) -> Visibility {
    if is_shown {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    }
}

fn light(side: Action, plan: &Terms) -> BoxShadow {
    let color = if side.is_chosen(plan) {
        GLOW
    } else {
        Color::NONE
    };
    BoxShadow::new(color, Val::ZERO, Val::ZERO, px(8), px(26))
}

/// A page with a picture behind it. What is on it is placed as in a window of `DESIGN`.
fn page(
    commands: &mut Commands,
    picture: &str,
    ratio: f32,
    covers: bool,
    add: impl FnOnce(&mut ChildSpawnerCommands),
) {
    let whole = Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        overflow: Overflow::clip(),
        ..default()
    };
    let behind = Node {
        position_type: PositionType::Absolute,
        flex_shrink: 0.0,
        ..default()
    };
    let inside = Node {
        width: px(DESIGN.x),
        height: px(DESIGN.y),
        flex_shrink: 0.0,
        ..default()
    };
    let color = BackgroundColor(NEARLY_BLACK);
    commands
        .spawn((Root, Lasting, whole.clone(), color, GlobalZIndex(28)))
        .with_children(|root| {
            root.spawn((Curtain, whole, Visibility::Hidden))
                .with_children(|curtain| {
                    curtain.spawn((Backdrop { ratio, covers }, behind, Picture::scene(picture)));
                    curtain.spawn(inside).with_children(add);
                });
        });
}

/// Where something is on a page.
pub fn at(left: f32, top: f32, width: f32, height: f32) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(left),
        top: px(top),
        width: px(width),
        height: px(height),
        ..default()
    }
}

pub fn add_button(
    parent: &mut ChildSpawnerCommands,
    action: impl Bundle,
    skin: Skin,
    text: &str,
    (width, height, size): (Val, f32, f32),
) {
    let node = Node {
        width,
        height: px(height),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    };
    let font = if skin == Skin::Main {
        BOLD
    } else {
        Handle::default()
    };
    parent.spawn((
        action,
        button_of(skin, node),
        children![label_in(font, text, size, TEXT)],
    ));
}

pub const WHOLE: (Val, f32, f32) = (Val::Percent(100.0), 54.0, 21.0);

/// With the match that was left last, if there is one to go on with.
fn add_title(page: &mut ChildSpawnerCommands, last: Option<&Entry>) {
    page.spawn((at(549.0, 22.0, 342.0, 240.0), Picture::logo()));
    let (width, top, height) = match last {
        Some(_) => (424.0, 264.0, 494.0),
        None => (424.0, 300.0, 431.0),
    };
    page.spawn(at((DESIGN.x - width) / 2.0, top, width, height))
        .with_children(|frame| {
            // Half of it is of each side.
            for (left, side) in [(0.0, Faction::Valemark), (0.5, Faction::HollowCourt)] {
                let half = Node {
                    overflow: Overflow::clip(),
                    ..at(left * width, 0.0, width / 2.0, height)
                };
                frame
                    .spawn(half)
                    .with_child((at(-left * width, 0.0, width, height), Skin::SlabOf(side)));
            }
            let list = Node {
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                row_gap: px(9),
                ..at(44.0, 0.0, width - 88.0, height)
            };
            frame.spawn(list).with_children(|list| {
                let new = Action::Go(Page::NewMatch);
                if let Some(last) = last {
                    library::add_continue(list, last);
                    add_button(list, new, Skin::Stone, "New match", WHOLE);
                } else {
                    let larger = (percent(100), 70.0, 24.0);
                    add_button(list, new, Skin::Main, "New match", larger);
                }
                let load = Action::Go(Page::Load);
                add_button(list, load, Skin::Stone, "Load match", WHOLE);
                let replays = Action::Go(Page::Replays);
                add_button(list, replays, Skin::Stone, "Replays", WHOLE);
                let settings = menu::Action::Settings;
                add_button(list, settings, Skin::Stone, "Settings", WHOLE);
                add_button(list, Action::Quit, Skin::Stone, "Quit", WHOLE);
            });
        });
    let corner = Node {
        position_type: PositionType::Absolute,
        right: px(28),
        bottom: px(20),
        ..default()
    };
    let version = concat!("Version ", env!("CARGO_PKG_VERSION"));
    page.spawn(corner).with_child(label(version, 17.0, FAINT));
}

/// A page's name, and the button that goes back.
pub fn add_head(page: &mut ChildSpawnerCommands, title: &str, back: Action) {
    let head = Node {
        align_items: AlignItems::Center,
        justify_content: JustifyContent::SpaceBetween,
        ..at(92.0, 24.0, DESIGN.x - 184.0, 70.0)
    };
    page.spawn(head).with_children(|head| {
        head.spawn(label_in(TITLE, title, 56.0, HEADING));
        add_button(head, back, Skin::Stone, "Back", (px(130), 54.0, 21.0));
    });
}

fn add_new_match(page: &mut ChildSpawnerCommands, plan: &Terms) {
    add_head(page, "New match", Action::Go(Page::Title));
    page.spawn(at(84.0, 146.0, 300.0, 28.0))
        .with_child(label_in(BOLD, "Your side", 21.0, HEADING));
    let sides = [
        (
            84.0,
            Faction::Valemark,
            "side",
            "Armoured riders, pikes and stone walls",
        ),
        (
            434.0,
            Faction::HollowCourt,
            "side-court",
            "A horde from the roots, with poison and fire",
        ),
    ];
    // Under both of them.
    for (left, side, ..) in sides {
        let action = Action::Side(side);
        let place = at(left, 190.0, CARD.x, CARD.y);
        page.spawn((Glow(action), place, light(action, plan)));
    }
    for (left, side, picture, about) in sides {
        add_side(page, left, side, picture, about, plan);
    }
    let panel = Node {
        flex_direction: FlexDirection::Column,
        row_gap: px(8),
        padding: UiRect::axes(px(46), px(38)),
        ..at(780.0, 136.0, 580.0, 558.0)
    };
    page.spawn((panel, Skin::SlabOf(Faction::Valemark)))
        .with_children(|panel| {
            let heading = |panel: &mut ChildSpawnerCommands, text: &str| {
                panel.spawn(label_in(BOLD, text, 19.0, HEADING));
            };
            let row = Node {
                column_gap: px(8),
                margin: UiRect::bottom(px(6)),
                ..default()
            };
            heading(panel, "Map");
            panel.spawn(row.clone()).with_children(|row| {
                for (place, picture, about) in [
                    (Place::Valley, "valley", "River and fords"),
                    (Place::Highland, "highland", "Broken high ground"),
                ] {
                    add_place(row, place, picture, about, plan);
                }
            });
            let choice = |row: &mut ChildSpawnerCommands, action: Action, text: &str| {
                let size = (percent(100), 46.0, 19.0);
                add_button(row, action, skin_of(action, plan), text, size);
            };
            heading(panel, "Enemy side");
            panel.spawn(row.clone()).with_children(|row| {
                for side in [Faction::Valemark, Faction::HollowCourt] {
                    let name = format!("The {}", side_name(side));
                    choice(row, Action::Enemy(side), &name);
                }
            });
            heading(panel, "Enemy skill");
            panel.spawn(row).with_children(|row| {
                for skill in [Skill::Easy, Skill::Medium, Skill::Hard] {
                    choice(row, Action::Skill(skill), &format!("{skill:?}"));
                }
            });
            heading(panel, "House rules");
            for (action, name, about) in [
                (
                    Action::Morale,
                    "Morale",
                    "Battalions that lose too many run away for a while",
                ),
                (
                    Action::Floods,
                    "Floods and ice",
                    "The river floods and freezes",
                ),
            ] {
                add_rule(panel, action, name, about, plan);
            }
        });
    let foot = Node {
        align_items: AlignItems::Center,
        justify_content: JustifyContent::SpaceBetween,
        ..at(780.0, 712.0, 580.0, 62.0)
    };
    page.spawn(foot).with_children(|foot| {
        foot.spawn((Line, label(&plan.sides(), 19.0, TEXT)));
        let size = (px(230), 62.0, 24.0);
        add_button(foot, Action::Begin, Skin::Main, "Start match", size);
    });
}

/// A side to play, as a large picture in its own frame.
fn add_side(
    page: &mut ChildSpawnerCommands,
    left: f32,
    side: Faction,
    picture: &str,
    about: &str,
    plan: &Terms,
) {
    let action = Action::Side(side);
    let (width, height) = (CARD.x, CARD.y);
    let card = picture_button(at(left, 190.0, width, height));
    page.spawn((action, card)).with_children(|card| {
        card.spawn((cover(), Picture::scene(picture), Pickable::IGNORE));
        card.spawn(soft_rim());
        let foot = Node {
            align_items: AlignItems::End,
            column_gap: px(14),
            ..at(34.0, height - 146.0, width - 64.0, 112.0)
        };
        card.spawn((foot, Pickable::IGNORE)).with_children(|foot| {
            let crest = Node {
                width: px(56),
                height: px(67),
                flex_shrink: 0.0,
                ..default()
            };
            let crests = match side {
                Faction::HollowCourt => "crest-court",
                _ => "crest",
            };
            foot.spawn((crest, Picture::sign(crests)));
            let words = Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(2),
                ..default()
            };
            foot.spawn(words).with_children(|words| {
                words.spawn(label_in(TITLE, side_name(side), 27.0, TEXT));
                words.spawn(label(about, 17.0, FAINT));
            });
        });
        let edge = at(-11.0, -11.0, width + 22.0, height + 22.0);
        card.spawn((edge, Skin::RimOf(side), Pickable::IGNORE));
        let you = Node {
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..at(width - 88.0, 26.0, 62.0, 36.0)
        };
        card.spawn((
            Mark(action),
            you,
            Skin::Main,
            shown_if(action.is_chosen(plan)),
            Pickable::IGNORE,
            children![label_in(BOLD, "You", 19.0, TEXT)],
        ));
    });
}

fn add_place(
    row: &mut ChildSpawnerCommands,
    place: Place,
    picture: &str,
    about: &str,
    plan: &Terms,
) {
    let action = Action::Place(place);
    let node = Node {
        width: percent(100),
        height: px(90),
        padding: UiRect::horizontal(px(10)),
        align_items: AlignItems::Center,
        column_gap: px(12),
        ..default()
    };
    row.spawn((action, button_of(skin_of(action, plan), node)))
        .with_children(|button| {
            let small = Node {
                width: px(84),
                height: px(68),
                flex_shrink: 0.0,
                ..default()
            };
            let edge = Outline::new(px(1), Val::ZERO, Color::BLACK);
            button.spawn((small, Picture::scene(picture), edge, Pickable::IGNORE));
            let words = Node {
                flex_direction: FlexDirection::Column,
                ..default()
            };
            button
                .spawn((words, Pickable::IGNORE))
                .with_children(|words| {
                    words.spawn(label_in(BOLD, place_name(place), 19.0, TEXT));
                    words.spawn(label(about, 17.0, TEXT));
                });
        });
}

/// A rule that is on or off, with a box to tick.
fn add_rule(
    panel: &mut ChildSpawnerCommands,
    action: Action,
    name: &str,
    about: &str,
    plan: &Terms,
) {
    let line = Node {
        column_gap: px(12),
        align_items: AlignItems::Center,
        height: px(46),
        ..default()
    };
    panel
        .spawn((action, bevy::ui_widgets::Button, Hovered::default(), line))
        .with_children(|line| {
            let square = Node {
                width: px(26),
                height: px(26),
                flex_shrink: 0.0,
                border: UiRect::all(px(2)),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            };
            let tick = Node {
                width: px(14),
                height: px(14),
                ..default()
            };
            line.spawn((
                square,
                BackgroundColor(Color::srgb(0.06, 0.075, 0.08)),
                BorderColor::all(Color::srgb(0.72, 0.56, 0.29)),
                Pickable::IGNORE,
                children![(
                    Mark(action),
                    tick,
                    BackgroundColor(GLOW),
                    shown_if(action.is_chosen(plan)),
                )],
            ));
            let words = Node {
                flex_direction: FlexDirection::Column,
                ..default()
            };
            line.spawn((words, Pickable::IGNORE))
                .with_children(|words| {
                    words.spawn(label_in(BOLD, name, 19.0, TEXT));
                    words.spawn(label(about, 17.0, FAINT));
                });
        });
}

/// A panel over the match, which is dimmed.
fn over_match(commands: &mut Commands, width: f32, add: impl FnOnce(&mut ChildSpawnerCommands)) {
    let screen = Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    };
    let panel = Node {
        width: px(width),
        margin: UiRect::top(px(90)),
        padding: UiRect::axes(px(46), px(42)),
        flex_direction: FlexDirection::Column,
        align_items: AlignItems::Center,
        row_gap: px(12),
        ..default()
    };
    // It stands on the frame's upper edge.
    let crown = at((width - 336.0) / 2.0, -122.0, 336.0, 160.0);
    let shade = BackgroundColor(NEARLY_BLACK.with_alpha(0.72));
    commands
        .spawn((Root, screen, shade, GlobalZIndex(28)))
        .with_children(|screen| {
            screen.spawn((panel, Skin::Slab)).with_children(|panel| {
                panel.spawn((crown, Picture::frame("crown")));
                add(panel);
            });
        });
}

fn add_pause_of_replay(panel: &mut ChildSpawnerCommands) {
    panel.spawn(label_in(TITLE, "Paused", 48.0, HEADING));
    let resume = Action::Go(Page::None);
    add_button(panel, resume, Skin::Main, "Resume", WHOLE);
    let settings = menu::Action::Settings;
    add_button(panel, settings, Skin::Stone, "Settings", WHOLE);
    let leave = Action::Go(Page::Replays);
    add_button(panel, leave, Skin::Stone, "Leave replay", WHOLE);
}

/// `after` says what comes of the match.
fn add_pause(panel: &mut ChildSpawnerCommands, about: &str, can_save: bool, after: &str) {
    panel.spawn(label_in(TITLE, "Paused", 48.0, HEADING));
    panel.spawn(label(about, 19.0, FAINT));
    let resume = Action::Go(Page::None);
    add_button(panel, resume, Skin::Main, "Resume", WHOLE);
    if can_save {
        let save = Action::Go(Page::Save);
        add_button(panel, save, Skin::Stone, "Save match", WHOLE);
    }
    let load = Action::Go(Page::Load);
    add_button(panel, load, Skin::Stone, "Load match", WHOLE);
    let settings = menu::Action::Settings;
    add_button(panel, settings, Skin::Stone, "Settings", WHOLE);
    let line = Node {
        width: percent(100),
        height: px(2),
        margin: UiRect::vertical(px(4)),
        ..default()
    };
    let gold = Color::srgb(0.79, 0.60, 0.27);
    let fades = LinearGradient::to_right(vec![
        ColorStop::auto(gold.with_alpha(0.0)),
        ColorStop::auto(gold),
        ColorStop::auto(gold.with_alpha(0.0)),
    ]);
    panel.spawn((line, BackgroundGradient::from(fades)));
    let leave = Action::Go(Page::Title);
    add_button(panel, leave, Skin::Stone, "Leave match", WHOLE);
    panel.spawn(label(after, 17.0, FAINT));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_choice_is_kept() {
        let mut plan = Terms::default();
        for choice in [
            Action::Side(Faction::HollowCourt),
            Action::Enemy(Faction::HollowCourt),
            Action::Place(Place::Highland),
            Action::Skill(Skill::Hard),
            Action::Morale,
            Action::Floods,
        ] {
            assert!(!choice.is_chosen(&plan), "{choice:?}");
            choice.choose(&mut plan);
            assert!(choice.is_chosen(&plan), "{choice:?}");
        }
        Action::Morale.choose(&mut plan);
        assert!(!plan.rules.morale, "a second click turns it off");
    }

    #[test]
    fn choosing_the_enemys_side_swaps_them() {
        let mut plan = Terms::default();
        Action::Side(Faction::HollowCourt).choose(&mut plan);
        assert_eq!(plan.enemy, Faction::Valemark);
        // Two of the same are possible too.
        Action::Enemy(Faction::HollowCourt).choose(&mut plan);
        assert_eq!([plan.side, plan.enemy], [Faction::HollowCourt; 2]);
    }

    #[test]
    fn a_picture_covers_every_window() {
        let hall = Backdrop {
            ratio: 16.0 / 9.0,
            covers: true,
        };
        for window in [(1440.0, 810.0), (1440.0, 1080.0), (1935.0, 810.0)] {
            let window = Vec2::from(window);
            let size = hall.size(window);
            assert!(size.cmpge(window - 0.01).all(), "{size} in {window}");
            assert!((size.x / size.y - hall.ratio).abs() < 0.001);
        }
        let title = Backdrop {
            ratio: 2.44,
            covers: false,
        };
        assert_eq!(title.size(Vec2::new(1440.0, 900.0)).y, 900.0);
    }
}
